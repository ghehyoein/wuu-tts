import argparse

import numpy as np

from runtime import Core


def inputs():
    rng = np.random.default_rng(21)

    def noise(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    n = 32
    return {
        "IPA2Tract-Lite": dict(cond=noise(1, n, 121), x_base=noise(1, n, 26),
                               alpha=np.ones(1, np.float32)),
        "Tract2Vox-Lite": dict(m27_norm=noise(1, n, 27), spk_seq=noise(1, n, 512),
                               env_rand=noise(1, 2, n * 2), n_wb=noise(1, 1, n * 320)),
        "SwiftF0": dict(audio=noise(1, 16000), fmin=np.array(60, np.float32),
                        fmax=np.array(500, np.float32)),
        "encoder": dict(mel=noise(1, 80, 3000)),
        "length": dict(hidden=noise(1, n, 768), length=np.array([n], np.int64)),
        "field": dict(z=noise(1, 80, n), prompt=noise(2, 80, n), style=noise(2, 192),
                      cond=noise(2, n, 512), tm=np.full(2, 0.5, np.float32),
                      bank=noise(13, 2, 2, 8, n, 64), bias=np.zeros(1, np.float32)),
        "vocoder": dict(mel=noise(1, 80, n)),
    }


def exercise(archive, low_disk, library=None):
    data = inputs()
    core = Core(archive, low_disk=low_disk, library=library).preload()
    results = {}
    for name, feed in data.items():
        result = core.run(name, feed)
        for key, value in result.items():
            if not value.size or not np.isfinite(value).all():
                raise ValueError((name, key))
            results[name, key] = value
        print(name, [v.shape for v in result.values()], flush=True)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive")
    cli.add_argument("--library")
    args = cli.parse_args()
    expected = exercise(args.archive, False)
    for library in ([None, args.library] if args.library else [None]):
        actual = exercise(args.archive, True, library)
        for key, ref in expected.items():
            if library and key[0] == "vocoder":
                np.testing.assert_allclose(actual[key], ref, atol=1e-4, rtol=1e-4)
            else:
                np.testing.assert_array_equal(actual[key], ref)
