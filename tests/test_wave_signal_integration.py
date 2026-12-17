"""End-to-end waveform → scientific signal processing regression."""
import json, math, os, subprocess, sys, tempfile, unittest
from pathlib import Path

from ssislib import load_vendored, signal
from ssislib.wave import sample_wave


class WaveSignalIntegration(unittest.TestCase):
    def test_wave_filters_spectrum_and_pcm(self):
        rate = 8000
        record = sample_wave([{"frequency_hz": 440, "amplitude": .5,
                               "phase_rad": math.pi / 2}],
                             sample_rate_hz=rate, samples=5120)
        samples = [record["values"]]
        self.assertAlmostEqual(samples[0][0], .5)
        self.assertAlmostEqual(signal.dominant_frequency(samples, rate=rate), 440, delta=2)
        low = signal.lowpass(samples, rate=rate, cutoff=800)
        high = signal.highpass(samples, rate=rate, cutoff=2000)
        self.assertGreater(signal.rms_amplitude(low), 4 * signal.rms_amplitude(high))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tone.wav"
            signal.write_wav(path, samples, rate=rate)
            wav = signal.read_wav(path)
            self.assertEqual(wav["rate"], rate)
            self.assertEqual(len(wav["samples"][0]), 5120)
            self.assertLessEqual(max(abs(a-b) for a,b in zip(wav["samples"][0], samples[0])), 1/32768)
            result = subprocess.run([sys.executable, "-S", "-m", "ssislib.signal", "wav-info", str(path)],
                                    cwd=Path(__file__).resolve().parents[1],
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["frames"], 5120)

    def test_invalid_nyquist_and_nonfinite(self):
        for frequency in (4000, 4001):
            with self.subTest(frequency=frequency), self.assertRaises(ValueError):
                sample_wave([{"frequency_hz": frequency, "amplitude": 1}], sample_rate_hz=8000, samples=8)
        with self.assertRaises(ValueError):
            signal.lowpass([[0.0]], rate=8000, cutoff=4000)
        with self.assertRaises(ValueError):
            signal.magnitude_spectrum([[float("nan")]])

    def test_sampled_wave_retains_offset_and_phase_through_fourier(self):
        rate, count = 1024, 128
        components = [
            {"frequency_hz": 32, "amplitude": .4, "phase_rad": .37},
            {"frequency_hz": 96, "amplitude": .2, "phase_rad": -.91},
        ]
        record = sample_wave(components, sample_rate_hz=rate, samples=count, offset=.1)
        bins = signal.fft(record["values"])
        self.assertAlmostEqual(bins[0][0], count * .1, delta=1e-12)
        self.assertAlmostEqual(bins[0][1], 0.0, delta=1e-12)
        for index, amplitude, phase in ((4, .4, .37), (12, .2, -.91)):
            self.assertAlmostEqual(bins[index][0], count * amplitude * math.sin(phase) / 2, delta=1e-12)
            self.assertAlmostEqual(bins[index][1], -count * amplitude * math.cos(phase) / 2, delta=1e-12)
        serialized = json.loads(json.dumps(bins, allow_nan=False))
        restored = signal.ifft(serialized)
        self.assertEqual(serialized, bins)
        self.assertEqual(len(restored), count)
        for index, (real, imag) in enumerate(restored):
            expected = (.1 + .4 * math.sin(math.tau * 32 * index / rate + .37)
                        + .2 * math.sin(math.tau * 96 * index / rate - .91))
            self.assertAlmostEqual(real, expected, delta=1e-12)
            self.assertAlmostEqual(imag, 0.0, delta=1e-12)

    def test_spectral_filter_requires_the_declared_conjugate_pair(self):
        rate, count = 1024, 128
        record = sample_wave([
            {"frequency_hz": 32, "amplitude": .4, "phase_rad": .37},
            {"frequency_hz": 96, "amplitude": .2, "phase_rad": -.91},
        ], sample_rate_hz=rate, samples=count, offset=.1)
        bins = signal.fft(record["values"])
        filtered = [pair[:] for pair in bins]
        filtered[12] = filtered[count - 12] = [0.0, 0.0]
        restored = signal.ifft(filtered)
        for index, (real, imag) in enumerate(restored):
            expected = .1 + .4 * math.sin(math.tau * 32 * index / rate + .37)
            self.assertAlmostEqual(real, expected, delta=1e-12)
            self.assertAlmostEqual(imag, 0.0, delta=1e-12)
        # An asymmetric spectral edit is complex, not silently repaired or projected to real.
        asymmetric = [pair[:] for pair in bins]
        asymmetric[12] = [0.0, 0.0]
        complex_wave = signal.ifft(asymmetric)
        self.assertGreater(max(abs(imag) for _real, imag in complex_wave), .09)
        self.assertGreater(max(abs(a[0] - b[0]) for a, b in zip(complex_wave, restored)), .09)

    def test_pcm_quantization_error_is_separate_from_fourier_roundtrip(self):
        rate, count = 8000, 256
        record = sample_wave([
            {"frequency_hz": 250, "amplitude": .5, "phase_rad": .25},
            {"frequency_hz": 750, "amplitude": .125, "phase_rad": -.65},
        ], sample_rate_hz=rate, samples=count, offset=.0625)
        original = record["values"][:]
        with tempfile.TemporaryDirectory() as tmp:
            for width in (1, 2, 3, 4):
                with self.subTest(bits=8 * width):
                    path = Path(tmp) / f"pcm-{width}.wav"
                    signal.write_wav(path, [original], rate=rate, sampwidth=width)
                    wav = signal.read_wav(path)
                    self.assertEqual((wav["rate"], wav["sampwidth"], wav["channels"]), (rate, width, 1))
                    digitized = wav["samples"][0]
                    self.assertEqual(len(digitized), count)
                    quantization_error = max(abs(a - b) for a, b in zip(digitized, original))
                    self.assertGreater(quantization_error, 0.0)
                    self.assertLessEqual(quantization_error, .5 / (1 << (8 * width - 1)))
                    restored = signal.ifft(signal.fft(digitized))
                    self.assertEqual(len(restored), count)
                    self.assertLessEqual(max(abs(pair[0] - value) for pair, value in zip(restored, digitized)), 1e-12)
                    self.assertLessEqual(max(abs(pair[1]) for pair in restored), 1e-12)
        self.assertEqual(record["values"], original)

    def test_pcm_positive_endpoint_saturation_is_not_inverse_error(self):
        original = [-1.0, 1.0, .5, -.5, 0.0, .25, -.25, 0.0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "endpoints.wav"
            signal.write_wav(path, [original], rate=8000, sampwidth=2)
            digitized = signal.read_wav(path)["samples"][0]
        self.assertEqual(digitized[0], -1.0)
        self.assertEqual(digitized[1], 1.0 - 1 / 32768)
        self.assertEqual(digitized[2:], original[2:])
        restored = signal.ifft(signal.fft(digitized))
        for (real, imag), expected in zip(restored, digitized):
            self.assertAlmostEqual(real, expected, delta=1e-12)
            self.assertAlmostEqual(imag, 0.0, delta=1e-12)

    def test_fourier_declared_files_relocate_rename_and_detect_kernel_removal(self):
        cli = load_vendored("ssis_cli_args", "vendor/cli_args.py")
        probe = load_vendored("ssis_xprobe", "vendor/xprobe.py")
        repository = Path(__file__).resolve().parents[1]
        sources = {"signal.py": repository / "ssislib/signal.py",
                   "cli_args.py": repository / "vendor/cli_args.py"}
        originals = {name: path.read_bytes() for name, path in sources.items()}
        driver = (
            "import json, runpy, sys\n"
            "from pathlib import Path\n"
            "load = runpy.run_path(sys.argv[1])['load_vendored']\n"
            "wave = load('ssis_probe_' + Path(sys.argv[2]).stem, sys.argv[2])\n"
            "restored = wave.ifft([[4, 0], [0, -2], [0, 0], [0, 2]])\n"
            "assert len(restored) == 4\n"
            "assert all(abs(real - expected) < 1e-12 and abs(imag) < 1e-12 "
            "for (real, imag), expected in zip(restored, [1, 2, 1, 0]))\n"
            "print(json.dumps([restored, wave.fft([pair[0] for pair in restored])], allow_nan=False))\n"
        ).encode("utf-8")
        declared = {**originals, "observe.py": driver}
        identity = {name: name for name in declared}
        moved = {"signal.py": "science/renamed_wave.py", "cli_args.py": "support/control.py",
                 "observe.py": "runner/inspect_wave.py"}
        observations, failures = [], []

        def observe(workspace, placements):
            if observations:
                self.assertFalse(observations[-1].exists())
            observations.append(workspace)
            expected = {path.relative_to(workspace) for path in placements.values()}
            self.assertEqual({path.relative_to(workspace) for path in workspace.rglob("*") if path.is_file()}, expected)
            cwd = workspace
            if placements["signal.py"].relative_to(workspace).as_posix() != "signal.py":
                cwd = workspace / "unrelated cwd"
                cwd.mkdir()
            env = {name: os.environ[name] for name in ("SYSTEMROOT",) if name in os.environ}
            command = cli.Command((sys.executable, "-I", "-B", "-S", str(placements["observe.py"]),
                                   str(placements["cli_args.py"]), str(placements["signal.py"])))
            try:
                result = cli.run_command_bytes(command, cwd=cwd, env=env, timeout=10,
                                               max_output_bytes=16384)
                self.assertTrue(result.stdout)
                self.assertEqual(result.stderr, b"")
                return result.stdout
            except subprocess.CalledProcessError as exc:
                failures.append(exc.stderr)
                raise
            finally:
                self.assertEqual({path.relative_to(workspace) for path in workspace.rglob("*") if path.is_file()}, expected)

        cases = ((moved, {}, "pass", 3, 0),
                 (identity, {"python_renames": {"signal.py": {"_fft_parts": "_transform_parts"}}}, "pass", 0, 1),
                 (identity, {"python_deletions": {"signal.py": ["_fft_parts"]}}, "deletion_failed", 0, 1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, content in declared.items():
                (root / name).write_bytes(content)
            receipts = probe.relocation_probe_batch(
                root, [{"files": layout, **changes} for layout, changes, *_ in cases],
                observe=observe, max_bytes=256 * 1024)
            self.assertEqual([r["baseline_reused"] for r in receipts], [False, True, True])
            self.assertEqual(len({r["baseline_sha256"] for r in receipts}), 1)
            for (_, changes, status, paths_changed, contents_changed), receipt in zip(cases, receipts, strict=True):
                with self.subTest(changes=changes, paths_changed=paths_changed):
                    self.assertEqual(receipt["status"], status)
                    self.assertTrue(receipt["candidate_attempted"])
                    self.assertIsNotNone(receipt["baseline_sha256"])
                    self.assertNotEqual(receipt["baseline_snapshot_sha256"], receipt["candidate_snapshot_sha256"])
                    self.assertEqual(receipt["mutation_plan"]["relative_paths_changed"], paths_changed)
                    self.assertEqual(receipt["mutation_plan"]["contents_changed"], contents_changed)
                    self.assertEqual(receipt["error_type"], "CalledProcessError" if status == "deletion_failed" else None)
            self.assertEqual({name: (root / name).read_bytes() for name in declared}, declared)
        self.assertEqual(len(observations), 4)
        self.assertEqual(len(failures), 1)
        self.assertIn(b"NameError: name '_fft_parts'", failures[0])
        self.assertTrue(all(not workspace.exists() for workspace in observations))
        self.assertEqual({name: path.read_bytes() for name, path in sources.items()}, originals)

    def test_shared_compact_spectrum_and_noise(self):
        rate = 8000
        wave = sample_wave([{"frequency_hz": 440, "amplitude": .5,
                             "phase_rad": math.pi / 2}],
                           sample_rate_hz=rate, samples=5120)["values"]
        values = signal.compact_spectrum([wave], rate=rate, n_fft=256)
        freqs = signal.spectrum_frequencies(rate=rate, n_fft=256)
        self.assertEqual(len(values), 129)
        self.assertAlmostEqual(freqs[max((i for i, v in enumerate(values) if v is not None),
                                         key=lambda i: values[i])], 440, delta=rate/256)
        self.assertEqual(signal.compact_spectrum([[0.0]*64], rate=rate, n_fft=256), [None]*129)
        self.assertEqual(signal.spectrum_chunk([.5]*64, rate=rate, n_fft=256), [.5]*64+[0.0]*192)
        self.assertEqual(signal.fit_pcm([[.5, 2.0, -2.0]]), [[.25, 1.0, -1.0]])
        import random
        rng = random.Random(20261130)
        self.assertEqual(signal.uniform_noise(samples=16, seed=20261130, amplitude=.4),
                         [rng.uniform(-.4,.4) for _ in range(16)])
