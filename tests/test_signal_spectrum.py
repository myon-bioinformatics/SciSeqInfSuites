"""Spectrum and filter helpers in ssislib/signal.py (stdlib only; collected by pytest too).

    python3 -S -m unittest discover -s tests -p test_signal_spectrum.py
"""
from __future__ import annotations

import cmath, itertools, json, math, random, sys, unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ssislib import signal  # noqa: E402


RATE = 8000


def _sine(nframes, *, rate=RATE, freq=250, amp=0.5, channels=1, phase=0.0):
    out = []
    for _ in range(channels):
        out.append([
            amp * math.sin(2 * math.pi * freq * index / rate + phase)
            for index in range(nframes)
        ])
    return out


def _impulse(nframes, *, at=0, amp=1.0, channels=1):
    out = [[0.0] * nframes for _ in range(channels)]
    for channel in out:
        channel[at] = amp
    return out


def _silence(nframes, *, channels=1):
    return [[0.0] * nframes for _ in range(channels)]


def _rms(channel, start=0):
    values = channel[start:]
    return math.sqrt(sum(value * value for value in values) / len(values))


def _json_roundtrip(value):
    return json.loads(json.dumps(value, allow_nan=False))


class AudioSpectrumTests(unittest.TestCase):
    def test_ifft_dc_nyquist_and_single_sample(self):
        self.assertEqual(signal.ifft([[2.5, -3.0]]), [[2.5, -3.0]])
        self.assertEqual(signal.ifft([[8, 0], [0, 0], [0, 0], [0, 0]]),
                         [[2.0, 0.0]] * 4)
        self.assertEqual(signal.ifft([[0, 0], [0, 0], [4, 0], [0, 0]]),
                         [[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])

    def test_ifft_preserves_signed_complex_rotation(self):
        for index, direction in ((1, 1), (3, -1)):
            with self.subTest(index=index):
                bins = [[0.0, 0.0] for _ in range(4)]
                bins[index] = [4.0, 0.0]
                actual = signal.ifft(bins)
                expected = [[1, 0], [0, direction], [-1, 0], [0, -direction]]
                for pair, wanted in zip(actual, expected, strict=True):
                    for value, target in zip(pair, wanted, strict=True):
                        self.assertAlmostEqual(value, target, places=14)

    def test_ifft_matches_independent_inverse_dft_and_parseval(self):
        rng = random.Random(20261212)
        for length in (1, 2, 4, 8, 16, 32):
            with self.subTest(length=length):
                bins = [[rng.uniform(-2, 2), rng.uniform(-2, 2)] for _ in range(length)]
                before = _json_roundtrip(bins)
                actual = signal.ifft(iter(bins))
                expected = [sum(complex(*value) * cmath.exp(2j * math.pi * k * n / length)
                                for k, value in enumerate(bins)) / length
                            for n in range(length)]
                for (re, im), wanted in zip(actual, expected, strict=True):
                    self.assertAlmostEqual(re, wanted.real, places=12)
                    self.assertAlmostEqual(im, wanted.imag, places=12)
                self.assertAlmostEqual(sum(re * re + im * im for re, im in actual),
                                       sum(re * re + im * im for re, im in bins) / length,
                                       places=12)
                self.assertEqual(bins, before)
                self.assertEqual(_json_roundtrip(actual), actual)

    def test_ifft_scales_before_large_finite_butterflies(self):
        self.assertEqual(signal.ifft([[1e308, 0.0], [1e308, 0.0]]),
                         [[1e308, 0.0], [0.0, 0.0]])
        self.assertEqual(signal.ifft([[0.0, 1e308], [0.0, 1e308]]),
                         [[0.0, 1e308], [0.0, 0.0]])

    def test_ifft_rejects_malformed_or_nonfinite_spectra(self):
        invalid = (None, 0, "00", b"00", {}, {(1, 0)}, [], [[0, 0]] * 3,
                   [None], [0], ["00"], [[1]], [[1, 2, 3]], [{0: 1, 1: 2}],
                   [[True, 0]], [[0, False]], [["1", 0]], [[1j, 0]],
                   [[float("nan"), 0]], [[0, float("inf")]], [[float("-inf"), 0]],
                   [[10 ** 400, 0]], [[0, 10 ** 400]])
        for bins in invalid:
            with self.subTest(bins=bins), self.assertRaises(ValueError):
                signal.ifft(bins)

    def test_ifft_bounds_outer_and_pair_iterators(self):
        seen = []
        def spectrum():
            for index in itertools.count():
                seen.append(index)
                yield [0.0, 0.0]
        with patch.object(signal, "_MAX_IFFT_LENGTH", 8):
            self.assertEqual(signal.ifft([[0, 0]] * 8), [[0.0, 0.0]] * 8)
            with self.assertRaises(ValueError):
                signal.ifft(spectrum())
        self.assertEqual(seen, list(range(9)))
        pair = itertools.count()
        with self.assertRaises(ValueError):
            signal.ifft([pair])
        self.assertEqual(next(pair), 3)

    def test_fft_impulse_is_flat(self):
        bins = signal.fft(_impulse(8)[0])
        self.assertEqual(bins, [[1.0, 0.0]] * 8)
        self.assertEqual(_json_roundtrip(bins), bins)

    def test_fft_dc_and_length_one(self):
        bins = signal.fft([0.25, 0.25, 0.25, 0.25])
        self.assertEqual(bins[0], [1.0, 0.0])
        for real, imag in bins[1:]:
            self.assertAlmostEqual(real, 0.0, places=12)
            self.assertAlmostEqual(imag, 0.0, places=12)
        self.assertEqual(signal.fft([2.5]), [[2.5, 0.0]])

    def test_fft_sine_peak_bin_and_conjugate_symmetry(self):
        length, bin_index, amp = 64, 8, 0.5
        values = _sine(length, freq=bin_index * RATE / length, amp=amp)[0]
        bins = signal.fft(values)
        magnitudes = [math.hypot(real, imag) for real, imag in bins]
        peak = max(range(len(magnitudes)), key=magnitudes.__getitem__)
        self.assertEqual(peak, bin_index)
        self.assertAlmostEqual(magnitudes[bin_index], amp * length / 2, places=10)
        self.assertAlmostEqual(magnitudes[length - bin_index], amp * length / 2, places=10)
        # 前向き DFT: sin のピークビンの虚部は負（逆符号のツイドルとは区別する）
        self.assertAlmostEqual(bins[bin_index][0], 0.0, places=10)
        self.assertAlmostEqual(bins[bin_index][1], -amp * length / 2, places=10)
        for index in range(1, length):
            real, imag = bins[index]
            mirrored_real, mirrored_imag = bins[length - index]
            self.assertAlmostEqual(real, mirrored_real, places=12)
            self.assertAlmostEqual(imag, -mirrored_imag, places=12)

    def test_fft_parseval(self):
        values = [0.2, -0.5, 0.1, 0.7, -0.3, 0.0, 0.4, -0.1]
        bins = signal.fft(values)
        time_energy = sum(value * value for value in values)
        freq_energy = sum(real * real + imag * imag for real, imag in bins) / len(values)
        self.assertAlmostEqual(time_energy, freq_energy, places=12)
        self.assertAlmostEqual(signal.signal_energy([values]), time_energy, places=12)

    def test_signal_energy_and_rms_share_discrete_sample_contract(self):
        cases = (
            ([[3.0, 4.0]], 25.0),
            ([[0, 2, 0, 2]], 8.0),
            ([[1, -2], [3, -4]], 30.0),
            ([[]], 0.0),
            ([[0, 0], [0, 0]], 0.0),
        )
        for samples, expected in cases:
            with self.subTest(samples=samples):
                self.assertEqual(signal.signal_energy(samples), expected)
                count = sum(map(len, samples))
                self.assertAlmostEqual(signal.rms_amplitude(samples) ** 2 * count, expected, places=12)
        for invalid in ([], [[1], [1, 2]], [[float("nan")]], [[float("inf")]], [[True]], [[1e308]]):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    signal.signal_energy(invalid)

    def test_fft_rejects_non_power_of_two_and_bad_values(self):
        cases = (
            [],
            [1.0, 2.0, 3.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [float("nan"), 0.0, 0.0, 0.0],
            [float("inf"), 0.0, 0.0, 0.0],
            [float("-inf"), 0.0, 0.0, 0.0],
            [True, False, 0.0, 0.0],
            "abcd",
            0,
            None,
        )
        for values in cases:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    signal.fft(values)

    def test_fft_rejects_overflowing_result(self):
        with self.assertRaises(ValueError):
            signal.fft([1e308, 1e308])
        with self.assertRaises(ValueError):
            signal.fft([0.0, 1e308, 0.0, -1e308])
        # 実入力では中間結果が先に実部で溢れるので、虚部の検査は複素入力で確認する
        with self.assertRaises(ValueError):
            signal._fft_parts([0.0, 0.0], [1e308, 1e308])

    def test_magnitude_spectrum_sine_dc_impulse_and_stereo(self):
        length, bin_index, amp = 64, 8, 0.5
        freq = bin_index * RATE / length
        sine = _sine(length, freq=freq, amp=amp)
        mags = signal.magnitude_spectrum(sine)
        self.assertEqual(len(mags), 1)
        self.assertEqual(len(mags[0]), length // 2 + 1)
        self.assertEqual(mags[0].index(max(mags[0])), bin_index)
        self.assertAlmostEqual(mags[0][bin_index], amp * length / 2, places=10)

        dc = signal.magnitude_spectrum([[0.25] * 16])
        self.assertAlmostEqual(dc[0][0], 4.0, places=12)
        for value in dc[0][1:]:
            self.assertAlmostEqual(value, 0.0, places=12)

        impulse = signal.magnitude_spectrum(_impulse(8))
        self.assertEqual(impulse, [[1.0] * 5])

        left = _sine(length, freq=freq, amp=amp)[0]
        right = _sine(length, freq=4 * RATE / length, amp=1.0)[0]
        stereo = signal.magnitude_spectrum([left, right])
        self.assertEqual(stereo[0].index(max(stereo[0])), bin_index)
        self.assertEqual(stereo[1].index(max(stereo[1])), 4)
        self.assertEqual(_json_roundtrip(stereo), json.loads(json.dumps(stereo, allow_nan=False)))

    def test_magnitude_spectrum_rejects_non_power_of_two_and_overflow(self):
        with self.assertRaises(ValueError):
            signal.magnitude_spectrum([[0.0, 1.0, 0.0]])
        with self.assertRaises(ValueError):
            signal.magnitude_spectrum([[]])
        with self.assertRaises(ValueError):
            signal.magnitude_spectrum([[0.7e308, -0.7e308, -0.7e308, 0.7e308]])

    def test_stft_sine_peak_is_stable_across_frames(self):
        freq = 1000
        n_fft = 256
        samples = _sine(4096, freq=freq, amp=0.8)
        result = signal.stft(samples, rate=RATE, n_fft=n_fft, hop=64)
        self.assertEqual(result["rate"], RATE)
        self.assertEqual(result["n_fft"], n_fft)
        self.assertEqual(result["hop"], 64)
        self.assertEqual(result["window"], "hann")
        expected_bin = freq * n_fft / RATE
        self.assertEqual(expected_bin, 32)
        self.assertEqual(result["frequency"][32], freq)
        self.assertEqual(len(result["time"]), len(result["magnitude"][0]))
        self.assertEqual(result["time"][0], 0.0)
        self.assertEqual(result["time"][1], 64 / RATE)
        peaks = [frame.index(max(frame)) for frame in result["magnitude"][0]]
        self.assertTrue(peaks)
        self.assertEqual(set(peaks), {32})
        self.assertEqual(_json_roundtrip(result), json.loads(json.dumps(result, allow_nan=False)))

    def test_stft_empty_short_default_hop_and_stereo(self):
        empty = signal.stft([[], []], rate=RATE, n_fft=8)
        self.assertEqual(empty["hop"], 2)
        self.assertEqual(empty["time"], [])
        self.assertEqual(empty["magnitude"], [[], []])
        self.assertEqual(len(empty["frequency"]), 5)
        self.assertEqual(empty["frequency"][1], RATE / 8)

        short = signal.stft([[1.0, 0.0, 0.0]], rate=RATE, n_fft=8, hop=8)
        self.assertEqual(len(short["time"]), 1)
        self.assertEqual(len(short["magnitude"][0][0]), 5)

        two = signal.stft(_impulse(2, at=0), rate=RATE, n_fft=2)
        self.assertEqual(two["hop"], 1)
        self.assertEqual(len(two["magnitude"][0]), 2)

        stereo = signal.stft(
            [_sine(32, freq=1000)[0], _sine(32, freq=2000)[0]],
            rate=RATE,
            n_fft=16,
            hop=16,
        )
        self.assertEqual(len(stereo["magnitude"]), 2)
        self.assertEqual(len(stereo["magnitude"][0]), 2)

    def test_stft_does_not_mutate_input_and_rejects_bad_params(self):
        samples = _sine(16, freq=500)
        snapshot = [channel[:] for channel in samples]
        signal.stft(samples, rate=RATE, n_fft=8, hop=4)
        self.assertEqual(samples, snapshot)
        with self.assertRaises(ValueError):
            signal.stft(samples, rate=0, n_fft=8)
        for n_fft in (0, 1, 3, 8.0, True, False, -2, 5):
            with self.subTest(n_fft=n_fft):
                with self.assertRaises(ValueError):
                    signal.stft(samples, rate=RATE, n_fft=n_fft)
        for hop in (0, -1, 1.5, True, False):
            with self.subTest(hop=hop):
                with self.assertRaises(ValueError):
                    signal.stft(samples, rate=RATE, n_fft=8, hop=hop)
        for window in ("Hanning", "hamming", "", None, "Hann"):
            with self.subTest(window=window):
                with self.assertRaises(ValueError):
                    signal.stft(samples, rate=RATE, n_fft=8, window=window)

    def test_dominant_frequency_sine_dc_silence_and_padding(self):
        length, bin_index = 64, 8
        freq = bin_index * RATE / length
        self.assertEqual(
            signal.dominant_frequency(_sine(length, freq=freq, amp=0.5), rate=RATE),
            freq,
        )
        self.assertEqual(signal.dominant_frequency([[0.4] * 16], rate=RATE), 0.0)
        self.assertIsNone(signal.dominant_frequency(_silence(32), rate=RATE))
        self.assertIsNone(signal.dominant_frequency([[]], rate=RATE))
        self.assertIsNone(signal.dominant_frequency([[0.0, 0.0], [0.0, 0.0]], rate=RATE))
        # 非 2 の冪でも零埋めして測れる。5 周期の 250 Hz を 64 点に揃えたときと同じ周波数。
        padded = signal.dominant_frequency(_sine(80, freq=250, amp=0.8), rate=RATE)
        self.assertAlmostEqual(padded, 250.0, delta=RATE / 128)
        stereo = [_sine(64, freq=freq, amp=0.5)[0], _sine(64, freq=freq, amp=0.5)[0]]
        self.assertEqual(signal.dominant_frequency(stereo, rate=RATE), freq)
        self.assertEqual(signal.dominant_frequency([[1.0]], rate=RATE), 0.0)
        # インパルスは全ビン同位なので、同点は低い周波数（DC）を取る
        self.assertEqual(signal.dominant_frequency(_impulse(8), rate=RATE), 0.0)
        self.assertIsNone(_json_roundtrip(signal.dominant_frequency(_silence(4), rate=RATE)))
        self.assertEqual(_json_roundtrip(freq), freq)
        with self.assertRaises(ValueError):
            signal.dominant_frequency(_sine(16, freq=250), rate=True)
        with self.assertRaises(ValueError):
            signal.dominant_frequency(_sine(16, freq=250), rate=8000.0)

    def test_filter_passband_vs_stopband(self):
        nframes = 4096
        skip = 1024
        low = _sine(nframes, freq=100, amp=0.8)
        mid = _sine(nframes, freq=1000, amp=0.8)
        high = _sine(nframes, freq=2000, amp=0.8)
        lowpass_low = signal.lowpass(low, rate=RATE, cutoff=500)
        lowpass_high = signal.lowpass(high, rate=RATE, cutoff=500)
        self.assertGreater(_rms(lowpass_low[0], skip) / _rms(low[0], skip), 0.9)
        self.assertLess(_rms(lowpass_high[0], skip) / _rms(high[0], skip), 0.1)
        highpass_high = signal.highpass(high, rate=RATE, cutoff=500)
        highpass_low = signal.highpass(low, rate=RATE, cutoff=500)
        self.assertGreater(_rms(highpass_high[0], skip) / _rms(high[0], skip), 0.9)
        self.assertLess(_rms(highpass_low[0], skip) / _rms(low[0], skip), 0.1)
        band_mid = signal.bandpass(mid, rate=RATE, cutoff=1000, q=2)
        band_low = signal.bandpass(low, rate=RATE, cutoff=1000, q=2)
        self.assertGreater(_rms(band_mid[0], skip) / _rms(mid[0], skip), 0.9)
        self.assertLess(_rms(band_low[0], skip) / _rms(low[0], skip), 0.1)
        self.assertEqual(_json_roundtrip(lowpass_low[0][skip:skip + 4]), json.loads(json.dumps(lowpass_low[0][skip:skip + 4], allow_nan=False)))

    def test_filter_impulse_is_stable_and_finite(self):
        impulse = _impulse(512, at=0)
        for name, output in (
            ("lowpass", signal.lowpass(impulse, rate=RATE, cutoff=500)),
            ("highpass", signal.highpass(impulse, rate=RATE, cutoff=500)),
            ("bandpass", signal.bandpass(impulse, rate=RATE, cutoff=1000, q=2)),
        ):
            with self.subTest(name=name):
                values = output[0]
                self.assertTrue(all(math.isfinite(value) for value in values))
                self.assertGreater(max(abs(value) for value in values), 0.0)
                tail = _rms(values, 256)
                head = _rms(values, 0) * math.sqrt(512 / 256)
                # 頭部の実効値（全体）より尾部は十分小さい
                self.assertLess(tail, 0.05)
                self.assertLess(tail, head)

    def test_filter_silence_empty_stereo_and_no_mutation(self):
        self.assertEqual(signal.lowpass(_silence(8), rate=RATE, cutoff=500), _silence(8))
        self.assertEqual(signal.highpass([[], []], rate=RATE, cutoff=500), [[], []])
        left = _sine(64, freq=200, amp=0.6)[0]
        right = _sine(64, freq=2000, amp=0.6)[0]
        source = [left[:], right[:]]
        filtered = signal.lowpass(source, rate=RATE, cutoff=400)
        self.assertEqual(source, [left, right])
        only_left = signal.lowpass([left], rate=RATE, cutoff=400)
        only_right = signal.lowpass([right], rate=RATE, cutoff=400)
        self.assertEqual(filtered[0], only_left[0])
        self.assertEqual(filtered[1], only_right[0])
        # 既定の Q でも同じ経路を通す
        self.assertEqual(len(signal.lowpass([left], rate=RATE, cutoff=400)[0]), 64)
        self.assertEqual(len(signal.bandpass([left], rate=RATE, cutoff=400)[0]), 64)

    def test_filter_rejects_bad_cutoff_q_and_rate(self):
        samples = _sine(16, freq=250)
        for cutoff in (0, -1, 0.0, RATE / 2, RATE / 2 + 1, RATE, float("nan"), float("inf"), True, False, "500"):
            with self.subTest(cutoff=cutoff):
                with self.assertRaises(ValueError):
                    signal.lowpass(samples, rate=RATE, cutoff=cutoff)
        for q in (0, -1, 0.0, float("nan"), float("inf"), True, False, "1"):
            with self.subTest(q=q):
                with self.assertRaises(ValueError):
                    signal.highpass(samples, rate=RATE, cutoff=500, q=q)
        for rate in (0, -1, 8000.0, True, False, "8000"):
            with self.subTest(rate=rate):
                with self.assertRaises(ValueError):
                    signal.bandpass(samples, rate=rate, cutoff=500)
        # 係数や出力が非有限になる極端な値も ValueError
        with self.assertRaises(ValueError):
            signal.lowpass(samples, rate=RATE, cutoff=500, q=1e-320)
        with self.assertRaises(ValueError):
            signal.highpass([[1e308] * 8], rate=RATE, cutoff=100)
        # ナイキスト未満のカットオフは受け入れる
        edge = signal.lowpass(samples, rate=RATE, cutoff=3999)
        self.assertEqual(len(edge[0]), 16)
        self.assertTrue(all(math.isfinite(value) for value in edge[0]))

    def test_samples_structure_errors_shared_with_existing_helpers(self):
        cases = (
            [],
            "mono",
            b"xx",
            0,
            None,
            [0.5],
            ["abc"],
            [[0.0], [0.0, 1.0]],
            [[float("nan")]],
            [[float("inf")]],
            [[True]],
        )
        for samples in cases:
            with self.subTest(samples=samples):
                with self.assertRaises(ValueError):
                    signal.magnitude_spectrum(samples)
                with self.assertRaises(ValueError):
                    signal.dominant_frequency(samples, rate=RATE)
                with self.assertRaises(ValueError):
                    signal.lowpass(samples, rate=RATE, cutoff=500)

    def test_window_shape_keyword_only_rate_and_padding_length(self):
        self.assertEqual(len(signal.hann_periodic(4)), 4)
        self.assertAlmostEqual(signal.hann_periodic(4)[0], 0.0, places=12)
        self.assertAlmostEqual(signal.hann_periodic(4)[1], 0.5, places=12)
        self.assertAlmostEqual(signal.hann_periodic(4)[2], 1.0, places=12)
        self.assertAlmostEqual(signal.hann_periodic(4)[3], 0.5, places=12)

        samples = _sine(16, freq=250)
        with self.assertRaises(TypeError):
            signal.stft(samples, RATE, n_fft=8)
        with self.assertRaises(TypeError):
            signal.dominant_frequency(samples, RATE)
        with self.assertRaises(TypeError):
            signal.lowpass(samples, RATE, cutoff=500)
        with self.assertRaises(TypeError):
            signal.highpass(samples, RATE, cutoff=500)
        with self.assertRaises(TypeError):
            signal.bandpass(samples, RATE, cutoff=500)

        with self.assertRaises(ValueError) as ctx:
            signal.stft(samples, rate=RATE, n_fft=8, hop=0)
        self.assertIn("hop", str(ctx.exception))

        one = signal.stft([[1.0]], rate=RATE, n_fft=4)
        self.assertEqual(len(one["time"]), 1)
        self.assertEqual(len(one["magnitude"][0]), 1)
        four = signal.stft([[1.0, 0.0, 0.0, 0.0]], rate=RATE, n_fft=4, hop=4)
        self.assertEqual(len(four["time"]), 1)

        two = signal.dominant_frequency([[1.0, -1.0]], rate=RATE)
        self.assertEqual(two, 4000.0)
        # 5 標本・1 周期は次の 2 の冪 8 に零埋めし、1000 Hz が立つ（16 にすると 1500 Hz）
        five = [math.sin(2 * math.pi * index / 5) for index in range(5)]
        self.assertEqual(signal.dominant_frequency([five], rate=RATE), 1000.0)

    def test_defaults_rate_one_and_rbj_coefficients(self):

        samples = _sine(512, freq=250, amp=0.5)
        default_stft = signal.stft(samples, rate=RATE)
        self.assertEqual(default_stft["n_fft"], 256)
        self.assertEqual(default_stft["hop"], 64)
        self.assertEqual(len(default_stft["frequency"]), 129)
        short = signal.stft(_sine(64, freq=250), rate=RATE, n_fft=16)
        self.assertEqual(short["hop"], 4)
        self.assertEqual(len(short["time"]), 16)
        hop_one = signal.stft(_impulse(8), rate=RATE, n_fft=4, hop=1)
        self.assertEqual(hop_one["hop"], 1)
        self.assertEqual(len(hop_one["time"]), 8)

        self.assertEqual(
            signal.lowpass(samples, rate=RATE, cutoff=400),
            signal.lowpass(samples, rate=RATE, cutoff=400, q=1 / math.sqrt(2)),
        )
        self.assertEqual(
            signal.highpass(samples, rate=RATE, cutoff=400),
            signal.highpass(samples, rate=RATE, cutoff=400, q=1 / math.sqrt(2)),
        )
        self.assertEqual(
            signal.bandpass(samples, rate=RATE, cutoff=400),
            signal.bandpass(samples, rate=RATE, cutoff=400, q=1.0),
        )

        rate_one = [[0.25, -0.25, 0.25, -0.25]]
        self.assertIsInstance(signal.dominant_frequency(rate_one, rate=1), float)
        self.assertEqual(signal.stft(rate_one, rate=1, n_fft=4)["rate"], 1)
        self.assertEqual(len(signal.lowpass(rate_one, rate=1, cutoff=0.25)[0]), 4)

        # RBJ cookbook at fs=8000, f0=1000 (π/4), Q=1/√2: alpha = 1/2.
        cutoff, q = 1000, 1 / math.sqrt(2)
        low = signal._rbj_biquad_coeffs("lowpass", RATE, cutoff, q)
        high = signal._rbj_biquad_coeffs("highpass", RATE, cutoff, q)
        band = signal._rbj_biquad_coeffs("bandpass", RATE, cutoff, q)
        self.assertAlmostEqual(low[0], 0.09763107293781748, places=12)
        self.assertAlmostEqual(low[1], 0.19526214587563495, places=12)
        self.assertAlmostEqual(low[2], 0.09763107293781748, places=12)
        self.assertAlmostEqual(low[3], -0.9428090415820635, places=12)
        self.assertAlmostEqual(low[4], 1 / 3, places=12)
        self.assertAlmostEqual(high[0], 0.5690355937288492, places=12)
        self.assertAlmostEqual(high[1], -1.1380711874576983, places=12)
        self.assertAlmostEqual(high[2], 0.5690355937288492, places=12)
        self.assertAlmostEqual(high[3], -0.9428090415820635, places=12)
        self.assertAlmostEqual(high[4], 1 / 3, places=12)
        self.assertAlmostEqual(band[0], 1 / 3, places=12)
        self.assertAlmostEqual(band[1], 0.0, places=12)
        self.assertAlmostEqual(band[2], -1 / 3, places=12)
        self.assertAlmostEqual(band[3], -0.9428090415820635, places=12)
        self.assertAlmostEqual(band[4], 1 / 3, places=12)
        band_q1 = signal._rbj_biquad_coeffs("bandpass", RATE, cutoff, 1.0)
        self.assertAlmostEqual(band_q1[0], 0.2612038749637414, places=12)
        self.assertAlmostEqual(band_q1[2], -0.2612038749637414, places=12)

        constant = [[0.5] * 2048]
        low_dc = signal.lowpass(constant, rate=RATE, cutoff=500)
        high_dc = signal.highpass(constant, rate=RATE, cutoff=500)
        band_dc = signal.bandpass(constant, rate=RATE, cutoff=500)
        self.assertAlmostEqual(low_dc[0][-1], 0.5, places=6)
        self.assertAlmostEqual(high_dc[0][-1], 0.0, places=6)
        self.assertAlmostEqual(band_dc[0][-1], 0.0, places=6)

    def test_new_functions_do_not_call_log_scale(self):

        source = (ROOT / "ssislib" / "signal.py").read_text(encoding="utf-8")
        start = source.index("def _is_power_of_two")
        end = source.index("def main(argv=None):")
        self.assertNotIn("log_scale", source[start:end])

    def test_feature_list_names_the_new_functions(self):
        doc = signal.__doc__
        for name in ("fft", "magnitude_spectrum", "stft", "dominant_frequency", "lowpass", "highpass", "bandpass"):
            self.assertIn(name, doc)


class PitchTests(unittest.TestCase):
    """🎼 The note a recording plays, and where a sampler's transposition lands."""
    RATE = 16000

    def _note(self, frequency, amplitudes, frames=9000):
        return [[sum(amplitude * math.sin(2 * math.pi * (k + 1) * frequency * n / self.RATE)
                     for k, amplitude in enumerate(amplitudes) if (k + 1) * frequency < self.RATE / 2) for n in range(frames)]]

    def _hear(self, samples):
        return signal.fundamental_frequency(samples, rate=self.RATE, frames=8192)

    def test_the_fundamental_is_heard_under_a_louder_overtone(self):
        import random
        rng = random.Random(20261208)
        for frequency in [110.0, 440.0, 1975.5] + [rng.uniform(60, 1900) for _ in range(6)]:
            amplitudes = [rng.uniform(0.05, 0.2), 1.0, rng.uniform(0.4, 0.8)]       # weak 1st, loud 2nd, clear 3rd
            with self.subTest(frequency=frequency, amplitudes=amplitudes):
                samples = self._note(frequency, amplitudes)
                heard = self._hear(samples)
                self.assertLess(abs(1200 * math.log2(heard / frequency)), 3)
                if 3 * frequency < self.RATE / 2:
                    loudest = signal.dominant_frequency([samples[0][:8192]], rate=self.RATE)
                    self.assertLess(abs(1200 * math.log2(loudest / (2 * frequency))), 30)   # the loudest bin is the octave

    def test_a_short_period_between_whole_lags(self):
        for frequency in (3520.0, 4186.0):                                           # ~4 frames a period at 16 kHz
            with self.subTest(frequency=frequency):
                self.assertLess(abs(1200 * math.log2(self._hear(self._note(frequency, [1.0])) / frequency)), 3)

    def test_a_transposed_recording_lands_on_the_expected_note(self):
        recorded = self._note(220.0, [1.0, 0.5, 0.25], frames=20000)                 # A3
        self.assertEqual(signal.pitch(self._hear(recorded))["note"], "A3")
        for semitones, note in ((12, "A4"), (7, "E4"), (1, "A#3"), (-5, "E3"), (-12, "A2")):
            with self.subTest(semitones=semitones):
                played = signal.resample(recorded, 2 ** (semitones / 12))
                self.assertEqual(len(played[0]), int(19999 / 2 ** (semitones / 12)) + 1)
                heard = signal.pitch(self._hear(played))
                self.assertEqual(heard["note"], note)
                self.assertLess(abs(heard["cents"]), 3)

    def test_note_names_and_cents(self):
        self.assertEqual(signal.pitch(440), {"frequency_hz": 440.0, "midi": 69, "note": "A4", "note_hz": 440.0, "cents": 0.0})
        flat = signal.pitch(440 * 2 ** (-8.25 / 12))                                 # a quarter of a semitone under C#4
        self.assertEqual((flat["note"], flat["midi"]), ("C#4", 61))
        self.assertAlmostEqual(flat["cents"], -25.0)
        self.assertEqual(signal.pitch(415, a4=415)["note"], "A4")
        self.assertEqual(signal.pitch(16.35)["note"], "C0")
        json.dumps(flat, allow_nan=False)

    def test_silence_and_bad_arguments(self):
        self.assertIsNone(self._hear([[0.0] * 100]))
        self.assertIsNone(self._hear([[]]))
        self.assertEqual(signal.resample([[]], 2), [[]])
        self.assertEqual(signal.resample([[0.0, 1.0, 2.0]], 0.5), [[0.0, 0.5, 1.0, 1.5, 2.0]])
        for bad in ({"frames": 1000}, {"frames": 32}, {"low": 0}, {"high": 9000}, {"low": 500, "high": 400}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                signal.fundamental_frequency([[0.0, 1.0]], rate=self.RATE, **bad)
        for bad in (0, -1, float("nan"), True, "2"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    signal.resample([[0.0]], bad)
                with self.assertRaises(ValueError):
                    signal.pitch(bad)


class ScoreTests(unittest.TestCase):
    """🎹 Note names ⇄ MIDI ⇄ Hz, and a typed track (notes, rests, degrees, chords) as a timed score."""

    def test_note_names_keys_and_frequencies(self):
        self.assertEqual([signal.note_number(name) for name in ("A4", "a4", "C-1", "G9", "D♭4", "C#4", "Db4", "C♯4")],
                         [69, 69, 0, 127, 61, 61, 61, 61])
        self.assertEqual([signal.note_number(key) for key in ("C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B")],
                         list(range(12)))
        self.assertEqual(signal.note_number("B♭"), signal.note_number("A#"))
        self.assertEqual((signal.note_number("C♭"), signal.note_number("B#")), (11, 0))
        self.assertEqual(signal.note_frequency("A4"), 440.0)
        self.assertEqual(signal.note_frequency(69, a4=415), 415.0)
        self.assertAlmostEqual(signal.note_frequency("B♭4"), 440 * 2 ** (1 / 12))
        self.assertEqual(signal.pitch(signal.note_frequency("C#4"))["note"], "C#4")           # … and back
        for bad in ("H4", "C10", "G#9", "C-2", "", "4", "C♭♭4", "C 4", None, 4):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                signal.note_number(bad)
        for bad in ("C", "", None, True, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                signal.note_frequency(bad)

    def test_typed_notes_as_a_timed_score(self):
        self.assertEqual(signal.note_plan("A4 C5", 120, 8), [
            {"note": "A4", "midi": 69, "start_us": 0, "duration_us": 250000},
            {"note": "C5", "midi": 72, "start_us": 250000, "duration_us": 250000}])
        self.assertEqual([row["note"] for row in signal.note_plan("c3, e♭4\tF♯4 Gb5")], ["C3", "Eb4", "F#4", "Gb5"])
        self.assertEqual(signal.note_plan("C-1", 300, 4)[0], {"note": "C-1", "midi": 0, "start_us": 0, "duration_us": 200000})
        self.assertEqual([row["start_us"] for row in signal.note_plan("A4 C5 E5", 137, 8)], [0, 218978, 437956])
        self.assertEqual(len(signal.note_plan("C4 " * 256)), 256)
        for text, bpm, unit in (("", 120, 8), ("C4", True, 8), ("C4", 120, True), ("C4", 29, 8), ("C4", 301, 8), ("C4", 120, 3),
                                ("G#9", 120, 8), ("C4 " * 257, 120, 8), ("C", 120, 8), ("not-a-note", 120, 8), (None, 120, 8),
                                ("C4 " + "x" * 8192, 120, 8), ("C4/4", 120, 8), ("C4/", 120, 8), ("Am", 120, 8), ([], 120, 8),
                                (["C4", 4], 120, 8), ("♩", 120, 8), ("♩C4", 120, 8), ("C4♩x", 120, 8), ("C4/E", 120, 8),
                                ("-", 120, 8), ("C4 -♩", 120, 8), ("Null", 120, 8), ("none", 120, 8)):
            with self.subTest(text=str(text)[:12], bpm=bpm, unit=unit), self.assertRaises(ValueError):
                signal.note_plan(text, bpm, unit)

    def test_note_values_rests_degrees_and_a_moved_track(self):
        # ♩ a pitch, then its note value as marks that add up; null rests; a degree of the key sounds its root (from middle C upward)
        plan = signal.note_plan("C4♩ null♪ I🎵 vi D♭4♬ null🎶 E4♩♪ G4\ufe0f", 120, 8, "B♭", 2)
        self.assertEqual([(row["note"], row["midi"], row["start_us"], row["duration_us"]) for row in plan], [
            ("D4", 62, 0, 500_000), (None, None, 500_000, 250_000), ("C5", 72, 750_000, 1_000_000), ("A5", 81, 1_750_000, 250_000),
            ("D#4", 63, 2_000_000, 125_000), (None, None, 2_125_000, 2_000_000), ("F#4", 66, 4_125_000, 750_000), ("A4", 69, 4_875_000, 250_000)])
        for unit, length in ((1, 2_000_000), (2, 1_000_000), (4, 500_000), (8, 250_000), (16, 125_000)):
            self.assertEqual(signal.note_plan("C4 C4", 120, unit)[1]["start_us"], length)
        self.assertEqual([row["duration_us"] for row in signal.note_plan("C4♬ C4♪ C4♩ C4🎵 C4🎶 C4♩♩ C4🎶🎶", 120)],
                         [125_000, 250_000, 500_000, 1_000_000, 2_000_000, 1_000_000, 4_000_000])
        # 🎚 a track moves as a whole: typed notes and degrees alike, −24…24 semitones; the key moves the degrees only
        typed = [row["midi"] for row in signal.note_plan("C4 I E4 V", 120, 8, "C")]
        for shift in (-24, -1, 0, 7, 24):
            with self.subTest(shift=shift):
                self.assertEqual([row["midi"] for row in signal.note_plan("C4 I E4 V", 120, 8, "C", shift)], [midi + shift for midi in typed])
        self.assertEqual([row["midi"] for row in signal.note_plan("C4 I E4 V", 120, 8, "D")], [60, 62, 64, 69])
        self.assertEqual(signal.note_plan("E♭4 e♭4", 120, 8, "C", 0)[0]["note"], "Eb4")                # as typed when it stays put
        # a degree off the scale, the natural minor scale of a minor key, and a chord's ending or bass (its root still sounds)
        self.assertEqual([row["midi"] for row in signal.note_plan("I ♭III bIII ♯IV #iv vii VII7 I/III ii on V", 120, 8, "C")],
                         [60, 63, 63, 66, 66, 71, 71, 60, 62])
        self.assertEqual([row["midi"] for row in signal.note_plan("i II III iv V VI VII ♯VII", 120, 8, "Am")], [69, 71, 72, 74, 76, 77, 79, 80])
        self.assertEqual([row["midi"] for row in signal.note_plan("I III", 120, 8, "F♯m")], [66, 69])
        marks = {1: "🎶", 2: "🎵", 4: "♩", 8: "♪", 16: "♬"}
        for seed in range(8):                                    # times come from the absolute position, never accumulated
            rng = random.Random(seed)
            bpm, values = rng.randint(30, 300), [rng.choice((1, 2, 4, 8, 16)) for _ in range(40)]
            plan, ticks = signal.note_plan(" ".join(rng.choice(("C4", "null", "iii")) + marks[value] for value in values), bpm), 0
            for row, value in zip(plan, values, strict=True):
                start, end = ((tick * 15_000_000 + bpm // 2) // bpm for tick in (ticks, ticks + 16 // value))
                self.assertEqual((row["start_us"], row["duration_us"]), (start, end - start))
                ticks += 16 // value
            self.assertTrue(all(left["start_us"] + left["duration_us"] == right["start_us"] for left, right in zip(plan, plan[1:])))
        for text, key, shift, says in (("C4", "H", 0, "key"), ("C4", "C4", 0, "key"), ("C4", "", 0, "key"), ("C4", None, 0, "key"),
                                       ("C4", "Cmm", 0, "key"), ("C4", "C minor", 0, "key"),
                                       ("C4", "C", 25, "transpose"), ("C4", "C", 1.0, "transpose"), ("C4", "C", True, "transpose"),
                                       ("G9", "C", 1, "MIDI"), ("C-1", "C", -1, "MIDI"), ("IX", "C", 0, "invalid note: IX"),
                                       ("Iv", "C", 0, "invalid note: Iv"), ("I/", "C", 0, "invalid note: I/"), ("I/H", "C", 0, "invalid note: I/H"),
                                       ("I on", "C", 0, "invalid note: on"), ("on I", "C", 0, "invalid note: on"), ("♭♭III", "C", 0, "invalid note")):
            with self.subTest(text=text, key=key, shift=shift), self.assertRaisesRegex(ValueError, says):
                signal.note_plan(text, 120, 8, key, shift)

    def test_chords_and_a_songs_parts_as_a_timed_score(self):
        # 🎹 with chords every chord's tones sound one after another; a list of texts is a song's parts in order
        parts = ["vi", "I V", "vi"]
        midi = [69, 72, 76, 60, 64, 67, 67, 71, 74, 69, 72, 76]
        for key, shift, bpm, step in (("C", 0, 120, 250_000), ("D", 2, 60, 500_000), ("B♭", 10, 120, 250_000), ("Bb", 10, 120, 250_000)):
            with self.subTest(key=key):
                plan = signal.note_plan(parts, bpm, 8, key, 0, True)
                self.assertEqual([row["midi"] for row in plan], [number + shift for number in midi])
                self.assertEqual([row["part"] for row in plan], [0] * 3 + [1] * 6 + [2] * 3)
                self.assertEqual([row["start_us"] for row in plan], [index * step for index in range(12)])
                self.assertEqual({row["duration_us"] for row in plan}, {step})
                self.assertAlmostEqual(signal.note_frequency(plan[0]["note"]), 440 * 2 ** ((midi[0] + shift - 69) / 12))
        for bpm in (137, 256):
            self.assertEqual([row["start_us"] for row in signal.note_plan(parts, bpm, 8, "C", 0, True)],
                             [(index * 30_000_000 + bpm // 2) // bpm for index in range(12)])
        self.assertEqual([row["duration_us"] for row in signal.note_plan(parts, 256, 8, "C", 0, True)][:4], [117188, 117187, 117188, 117187])

        def tones(text, key="C"):
            return [[row["midi"] for row in signal.note_plan(chord, 120, 8, key, 0, True)] for chord in text.split()]

        self.assertEqual(tones("viidim7 vii°7 V7 i"), [[71, 74, 77, 80]] * 2 + [[67, 71, 74, 77], [60, 63, 67]])
        self.assertEqual(len(signal.note_plan("i vii°7 V7", 30, 8, "F#", 0, True)), 3 + 4 + 4)
        # typed directly: a chord name (G7 is the dominant seventh here, a G in octave 7 without chords)
        self.assertEqual(tones("C Am G7 Bdim F♯m7 B♭"), [[60, 64, 67], [69, 72, 76], [67, 71, 74, 77], [71, 74, 77], [66, 69, 73, 76], [70, 74, 77]])
        self.assertEqual(signal.note_plan("G7")[0]["midi"], 103)
        # every ending, on a name and on a degree: 6 / 7 / add9 / add11 keep the chord's own third; Vm is v
        self.assertEqual(tones("C6 Cm6 Cmaj7 CM7 C△7 Cm7 Cm7♭5 Cm7b5 Cm7-5 Cø7 Csus2 Csus4 Cadd9 Cadd11 Cdim C° Cdim7 Caug C+"), [
            [60, 64, 67, 69], [60, 63, 67, 69], *[[60, 64, 67, 71]] * 3, [60, 63, 67, 70], *[[60, 63, 66, 70]] * 4, [60, 62, 67], [60, 65, 67],
            [60, 64, 67, 74], [60, 64, 67, 77], *[[60, 63, 66]] * 2, [60, 63, 66, 69], *[[60, 64, 68]] * 2])
        self.assertEqual(tones("ii7 II7 ii6 iiadd9 Vm v IVmaj7 vii° viiø7 I+"), [
            [62, 65, 69, 72], [62, 66, 69, 72], [62, 65, 69, 71], [62, 65, 69, 76], *[[67, 70, 74]] * 2, [65, 69, 72, 76], [71, 74, 77], [71, 74, 77, 81], [60, 64, 68]])
        # ♭ / ♯ before a degree; the natural minor scale of a minor key (its relative major shares the chords)
        self.assertEqual(tones("♭III bVII ♯iv° ♭VImaj7"), [[63, 67, 70], [70, 74, 77], [66, 69, 72], [68, 72, 75, 79]])
        self.assertEqual(tones("i iv v III VI VII", "Am"), [[69, 72, 76], [74, 77, 81], [76, 79, 83], [72, 76, 79], [77, 81, 84], [79, 83, 86]])
        self.assertEqual({tone % 12 for chord in tones("i iv v III VI VII", "Am") for tone in chord},
                         {tone % 12 for chord in tones("vi ii iii I IV V", "C") for tone in chord})
        # 🎸 "/" or " on " names the bass: it sounds first, under the root, then the tones that are not the bass
        self.assertEqual(tones("C/E C/G I/III I/V Cmaj7/B Am/C"), [[52, 60, 67], [55, 60, 64], [52, 60, 67], [55, 60, 64], [59, 60, 64, 67], [60, 69, 76]])
        self.assertEqual(tones("I/♭III C/D F/C I/I"), [[51, 60, 64, 67], [50, 60, 64, 67], [60, 65, 69], [48, 64, 67]])
        self.assertEqual([row["midi"] for row in signal.note_plan("I on ♭III, IV, ii, v", 120, 8, "C", 0, True)],
                         [51, 60, 64, 67, 65, 69, 72, 62, 65, 69, 67, 70, 74])
        self.assertEqual([(row["midi"], row["part"]) for row in signal.note_plan(["IV", "I on III♩"], 120, 8, "C", 0, True)],
                         [(65, 0), (69, 0), (72, 0), (52, 1), (60, 1), (67, 1)])                    # "on" joins within a part
        self.assertEqual([(row["midi"], row["duration_us"]) for row in signal.note_plan("I on III♩ null♩ Am", 120, 8, "C", 12, True)],
                         [(64, 500_000), (72, 500_000), (79, 500_000), (None, 500_000), (81, 250_000), (84, 250_000), (88, 250_000)])
        self.assertEqual([row["part"] for row in signal.note_plan(["C4", "", "null"], 120)], [0, 2])   # an empty part adds nothing
        json.dumps(signal.note_plan(parts, 90, 8, "E♭", 0, True), allow_nan=False)
        self.assertEqual(len(signal.note_plan(["I " * 128] * 2, 120, 8, "C", 0, True)), 768)        # 256 tokens fit
        for text, says in (("C4", "unsupported chord: C4"), ("H", "unsupported chord: H"), ("Cm7b5x", "unsupported chord"),
                           ("am", "unsupported chord: am"), (["I " * 129] * 2, "1..256"), (["", ""], "1..256"), ("C/", "unsupported chord: C/"),
                           ("C/H", "unsupported chord: C/H"), ("C/E4", "unsupported chord"), ("Cmaj", "unsupported chord"), ("I/IX", "unsupported chord"), ("-", "unsupported chord: -")):
            with self.subTest(text=str(text)[:12]), self.assertRaisesRegex(ValueError, says):
                signal.note_plan(text, 120, 8, "C", 0, True)


class CochlearModelTests(unittest.TestCase):
    def test_erb_scale_round_trip_and_tonotopy(self):
        for freq in (100.0, 440.0, 1000.0, 3500.0):
            self.assertAlmostEqual(signal.erb_to_hz(signal.erb_rate(freq)), freq, places=6)
        bands = signal.cochlear_bands(rate=8000, channels=12, low_hz=120.0, high_hz=3200.0)
        self.assertEqual(len(bands), 12)
        self.assertTrue(all(bands[i]["center_hz"] < bands[i + 1]["center_hz"] for i in range(11)))

        rate = 8000
        low_tone = [[0.5 * math.sin(2 * math.pi * 250.0 * i / rate) for i in range(1600)]]
        high_tone = [[0.5 * math.sin(2 * math.pi * 2200.0 * i / rate) for i in range(1600)]]
        low_resp = signal.cochlear_response(low_tone, rate=rate, channels=12, low_hz=120.0, high_hz=3200.0)
        high_resp = signal.cochlear_response(high_tone, rate=rate, channels=12, low_hz=120.0, high_hz=3200.0)
        self.assertIsNotNone(low_resp["peak_channel"])
        self.assertIsNotNone(high_resp["peak_channel"])
        self.assertLess(low_resp["peak_channel"], high_resp["peak_channel"])
        self.assertLess(low_resp["channels"][low_resp["peak_channel"]]["center_hz"], 400.0)
        self.assertGreater(high_resp["channels"][high_resp["peak_channel"]]["center_hz"], 1500.0)

        silence = signal.cochlear_response([[0.0] * 800], rate=rate, channels=8)
        self.assertIsNone(silence["peak_channel"])
        self.assertTrue(all(ch["firing"] == 0.0 and ch["db"] is None for ch in silence["channels"]))

    def test_cochlear_rejects_invalid_arguments(self):
        with self.assertRaises(ValueError):
            signal.erb_rate(0.0)
        with self.assertRaises(ValueError):
            signal.erb_to_hz(-1.0)
        with self.assertRaises(ValueError):
            signal.cochlear_bands(rate=8000, channels=1)
        with self.assertRaises(ValueError):
            signal.cochlear_bands(rate=8000, low_hz=500.0, high_hz=400.0)
        with self.assertRaises(ValueError):
            signal.cochlear_response([[0.0] * 100], rate=8000, compression=0.0)


class IntegerWaveletTests(unittest.TestCase):
    def test_integer_haar_layout_and_inverse(self):
        for values, expected in (([], []), ([9], [9]), ([100, 101]*4, [100, 0, 0, 0, 1, 1, 1, 1]),
                                 ([1, 2, 3], [2, 2, 1]), ([-3, 0], [-2, 3]),
                                 ([0, 1, 2, 3, 4], [2, 3, 2, 1, 1])):
            with self.subTest(values=values):
                self.assertEqual(signal.integer_haar(iter(values)), expected)
                self.assertEqual(signal.inverse_integer_haar(expected), values)
        values = [-(1 << 63), (1 << 63) - 1, 1 << 100, -(1 << 100)]
        self.assertEqual(signal.inverse_integer_haar(signal.integer_haar(values)), values)

    def test_integer_haar_independent_exhaustive_oracle(self):
        def oracle(values):
            if len(values) < 2:
                return list(values)
            pairs = list(zip(values[::2], values[1::2]))
            averages = [(a + b) // 2 for a, b in pairs]
            if len(values) % 2:
                averages.append(values[-1])
            return oracle(averages) + [b - a for a, b in pairs]

        for n in range(8):
            for values in itertools.product((-2, 0, 3), repeat=n):
                coefficients = signal.integer_haar(values)
                self.assertEqual(coefficients, oracle(values))
                self.assertEqual(signal.inverse_integer_haar(coefficients), list(values))

    def test_integer_haar_generated_and_invalid(self):
        rng = random.Random(713)
        for n in (2, 3, 7, 16, 31, 63, 64, 65, 127, 128, 129, 1023, 1024, 1025):
            values = [rng.randrange(-(1 << 63), 1 << 63) for _ in range(n)]
            saved = values[:]
            coeff = signal.integer_haar(values)
            saved_coeff = coeff[:]
            self.assertEqual(len(coeff), n)
            self.assertEqual(signal.inverse_integer_haar(coeff), saved)
            self.assertEqual(values, saved)
            self.assertEqual(coeff, saved_coeff)
            self.assertEqual(signal.integer_haar(signal.inverse_integer_haar(values)), saved)
        for func in (signal.integer_haar, signal.inverse_integer_haar):
            for invalid in (None, 3, "123", b"123", bytearray(b"1"), [True], [1.0], [float("nan")], ["1"]):
                with self.subTest(func=func.__name__, invalid=invalid), self.assertRaises(ValueError):
                    func(invalid)
            with self.assertRaises(ValueError):
                func(itertools.repeat(0))

    def test_integer_wavelets_with_existing_storage_providers(self):
        import importlib
        import os
        from hashlib import sha256

        staged = os.environ.get("SSIS_STRUCTURE_PROVIDER_ROOT")
        if not staged:
            self.skipTest("sibling providers not staged")
        root = Path(staged).resolve(strict=True)
        talk_root = (root / "TalkCompress").resolve(strict=True)
        ccc_root = (root / "CaChereCyCle").resolve(strict=True)
        sys.path[:0] = [str(talk_root), str(ccc_root)]
        try:
            talk = importlib.import_module("talkcompress")
            codec = importlib.import_module("RulePeerCodec.numeric_rows")
            ccc = importlib.import_module("cacherecycle")
        finally:
            del sys.path[:2]
        for module, checkout in ((talk, talk_root), (codec, talk_root), (ccc, ccc_root)):
            self.assertTrue(Path(module.__file__).resolve().is_relative_to(checkout))

        rng = random.Random(827)
        cases = {
            "constant": [1000]*1025,
            "smooth": [1000+i//8 for i in range(1025)],
            "ramp": [1000+10*i for i in range(1025)],
            "periodic": [1000 + (i % 16) for i in range(1025)],
            "steps": [1000 if i < 512 else -1000 for i in range(1025)],
            "noise": [rng.randrange(-32768, 32768) for _ in range(1025)],
        }
        transforms = {
            "integer-haar/1": (signal.integer_haar, signal.inverse_integer_haar),
            "integer-cdf53/1": (signal.integer_cdf53, signal.inverse_integer_cdf53),
        }
        inverses = {"identity": tuple, **{name: pair[1] for name, pair in transforms.items()}}
        report = {}
        for name, values in cases.items():
            def receipt_for(method, encoding, original, packet):
                return json.dumps({"schema": "ssis-wavelet-storage-comparison/1",
                                   "method": method, "encoding": encoding,
                                   "length": len(values),
                                   "source_sha256": sha256(original).hexdigest(),
                                   "packet_sha256": sha256(packet).hexdigest()},
                                  sort_keys=True, separators=(",", ":")).encode("utf-8")

            result = talk.select_integer_transform(
                values, transforms=transforms, measure=ccc.measure_binary_cache,
                receipt_for=receipt_for)
            self.assertEqual(len(result["candidates"]), 6)
            self.assertTrue(all(row["status"] == "verified" for row in result["candidates"]))
            selected = result["selected"]
            baseline, = [row for row in result["candidates"]
                         if row["method"] == "identity" and row["encoding"] == "TNI1"]
            self.assertLessEqual(selected["total_bytes"], baseline["total_bytes"])
            self.assertEqual(selected["total_bytes"],
                             min(row["total_bytes"] for row in result["candidates"]))
            receipt = json.loads(selected["receipt"])
            self.assertEqual(receipt["method"], selected["method"])
            self.assertEqual(receipt["encoding"], selected["encoding"])
            self.assertEqual(receipt["packet_sha256"], sha256(selected["packet"]).hexdigest())
            width, rows = talk.unpack_integer_rows(selected["packet"])
            self.assertEqual(width, 1)
            restored = list(inverses[receipt["method"]](tuple(row[0] for row in rows)))
            self.assertEqual(restored, values)
            self.assertEqual(receipt["length"], len(restored))
            original = talk.pack_integer_rows(([x] for x in restored), columns=1)
            self.assertEqual(receipt["source_sha256"], sha256(original).hexdigest())
            report[name] = {"candidates": result["candidates"],
                            "preferred": {key: selected[key] for key in
                                          ("method", "encoding", "total_bytes")},
                            "identity_tni1_bytes": baseline["total_bytes"]}

        # Wider coefficients are mathematically valid but unavailable in
        # the existing signed integer packet. Keep identity as a candidate.
        extreme = [-(1 << 63), (1 << 63) - 1]
        result = talk.select_integer_transform(
            extreme, transforms=transforms, measure=ccc.measure_binary_cache,
            receipt_for=lambda method, encoding, original, packet: b"boundary fixture")
        self.assertTrue(any(row["method"] == "integer-haar/1" and
                            row["status"] == "unavailable" for row in result["candidates"]))
        selected = result["selected"]
        width, rows = talk.unpack_integer_rows(selected["packet"])
        self.assertEqual(width, 1)
        self.assertEqual(list(inverses[selected["method"]](tuple(row[0] for row in rows))), extreme)
        print(json.dumps({"schema": "ssis-wavelet-storage-experiment/1", "cases": report},
                         sort_keys=True, allow_nan=False))


class IntegerCDF53Tests(unittest.TestCase):
    def test_cdf53_layout_and_inverse(self):
        for values, expected in (([], []), ([9], [9]), ([-3, 0], [-1, 3]),
                                 ([0, 1, 2, 3, 4], [2, 4, 0, 0, 0]),
                                 ([0, 10, 20, 30, 40, 50, 60, 70, 80], [40, 80] + [0]*7)):
            self.assertEqual(signal.integer_cdf53(iter(values)), expected)
            self.assertEqual(signal.inverse_integer_cdf53(expected), values)

    def test_cdf53_independent_exhaustive_oracle(self):
        def oracle(xs):
            n = len(xs)
            if n < 2:
                return list(xs)
            # Reflect the missing neighbours in original index coordinates.
            d = {j: xs[j] - (xs[j-1] + xs[j+1 if j+1 < n else j-1])//2
                 for j in range(1, n, 2)}
            low = [xs[j] + (d[j-1 if j > 0 else j+1]
                            + d[j+1 if j+1 < n else j-1] + 2)//4
                   for j in range(0, n, 2)]
            return oracle(low) + list(d.values())

        for n in range(8):
            for values in itertools.product((-3, 0, 2), repeat=n):
                got = signal.integer_cdf53(values)
                self.assertEqual(got, oracle(values))
                self.assertEqual(signal.inverse_integer_cdf53(got), list(values))

    def test_cdf53_generated_and_invalid(self):
        rng = random.Random(731)
        for n in (0, 1, 2, 3, 4, 7, 15, 16, 17, 1023, 1024, 1025):
            values = [rng.randrange(-(1 << 100), 1 << 100) for _ in range(n)]
            saved = values[:]
            coeff = signal.integer_cdf53(values)
            saved_coeff = coeff[:]
            self.assertEqual(len(coeff), n)
            self.assertEqual(signal.inverse_integer_cdf53(coeff), saved)
            self.assertEqual(signal.integer_cdf53(signal.inverse_integer_cdf53(values)), saved)
            self.assertEqual(values, saved)
            self.assertEqual(coeff, saved_coeff)
        for func in (signal.integer_cdf53, signal.inverse_integer_cdf53):
            for invalid in (None, 3, "123", b"123", bytearray(b"1"), [True], [1.0], [float("nan")], ["1"]):
                with self.assertRaises(ValueError):
                    func(invalid)
            with self.assertRaises(ValueError):
                func(itertools.repeat(0))


class TransposeTextTests(unittest.TestCase):
    def test_transpose_text_shifts_notes_and_preserves_parts_and_rests(self):
        self.assertEqual(signal.transpose_text("C4 D♭4♩ null I V", 2), "D4 D#4♩ null I V")
        self.assertEqual(signal.transpose_text("Aメロ = C4 E4\nサビ = G4♬", -1), "Aメロ = B3 D#4\nサビ = F#4♬")
        self.assertEqual(signal.transpose_text("C4 E4", 0), "C4 E4")
        with self.assertRaises(ValueError):
            signal.transpose_text("C4", 25)
        with self.assertRaises(ValueError):
            signal.transpose_text("C-1", -1)


if __name__ == "__main__":
    unittest.main()
