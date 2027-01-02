# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the Opal v2 default and 9-feature baseline with NumPy, pandas and synthetic screens.

The 84-feature, seven-member default must match the frozen reference predictions to 1e-8.
These tests also cover the zero-shot gate, optional features and prediction intervals.
The baseline tests cover classic calibration, robust calibration and the Tukey step.
Release checks cover the optional feature builder, trainer cohort and cache errors.
"""
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
runpy.run_path(os.path.join(HERE, "tools", "use_checkout.py"))
from opal import fewshot
from opal.fewshot import (
    BUILD_ID, DEFAULT_BUILTIN, DEFAULT_FORMAT, EXTERNAL_FEATURES, TUKEY_C,
    Opal, OpalFewShot, OpalEnsemble, Z4, add_basic,
    default_predict_epistasis,
)
# Weights are release assets, not package data, so they resolve from the checkout, not from opal.
WEIGHTS_DIR = os.path.join(HERE, "release-assets", "fewshot")
W = os.path.join(WEIGHTS_DIR, "nine-feature-baseline.json")   # the 9-feature single-tree baseline (class Opal)
DEFAULT = os.path.join(WEIGHTS_DIR, "opal-fewshot.json")

def test_baseline_fallback_round_trip(tmp_path):
    screen = pd.DataFrame({"lab": ["test"] * 5, "sa": [-2., -1., 0., 1., 2.], "sb": [0., 1., 1., 0., .5],
                           "y": [-2., .5, 1., 1., 2.5]})
    model = Opal().train(screen, None)
    expected = model.predict(screen)
    pickle_path = tmp_path / "baseline.pkl"
    json_path = tmp_path / "baseline.json"
    model.save(pickle_path)
    model.to_json(json_path)
    for loaded in (Opal.load(pickle_path), Opal.from_json(json_path)):
        X = loaded.featurize(screen, None)
        loaded.calibrate(X)
        np.testing.assert_array_equal(loaded.predict(X), expected)
        assert loaded.n_params()["total"] == 4
        with pytest.raises(ValueError, match="intervals need k >= 2"):
            loaded.interval(X)

def test_classic_calibration():
    rng = np.random.default_rng(0)
    def screen(lab, n=300):
        sa, sb = rng.normal(-0.3, 0.5, n), rng.normal(-0.3, 0.5, n)
        D = pd.DataFrame(dict(lab=lab, key=[f"{lab}{i}" for i in range(n)], a=[f"G{i}" for i in range(n)], b=[f"H{i}" for i in range(n)], sa=sa, sb=sb))
        D["y"] = 0.9 * np.minimum(sa, sb) + 0.4 * np.maximum(sa, sb) + rng.normal(0, 0.1, n); return D
    assert BUILD_ID.startswith("2.")
    M = Opal.from_json(W, calibration="classic"); assert M.n_params()["total"] == 496
    X = add_basic(screen("T"))
    M.calibrate(None); assert np.array_equal(M.predict(X), X.MID.values)                                   # KO / unknown: MID (as in the first bundle)
    M.calibrate(None, technology="CRISPRi"); assert np.array_equal(M.predict(X), np.minimum(X.sa, X.sb).values)  # TZ1
    M.calibrate(None, technology="KO"); assert np.array_equal(M.predict(X), X.MID.values)
    P = pd.concat([screen("L1"), screen("L2")])                                                               # < 4 labs: Z4 fallback
    F = Opal("default").train(P, None); assert F.mode == "fallback" and F.n_params()["total"] == 4
    b = np.linalg.lstsq(Z4(add_basic(P)), P.y.values, rcond=None)[0]; F.calibrate(None)
    assert np.allclose(F.predict(X), Z4(X) @ b)
    print("classic calibration checks PASS")

def test_robust_without_tukey():
    assert BUILD_ID.startswith("2.")

    rng = np.random.default_rng(0); n = 400
    D = pd.DataFrame(dict(lab="T", key=[f"k{i}" for i in range(n)], a=[f"G{i%60}" for i in range(n)], b=[f"H{i%70}" for i in range(n)], sa=rng.normal(-0.3, 0.5, n), sb=rng.normal(-0.3, 0.5, n)))
    X = add_basic(D); X["gbm"] = X.MID + rng.normal(0, 0.05, n); X["y"] = 0.9 * X.lo + 0.4 * X.hi + rng.normal(0, 0.1, n)
    X.loc[:4, "y"] += 3.0   # five gross outliers among the measured pairs
    M = Opal.from_json(W, tukey=None); assert M.calibration == "robust" and M.n_params()["total"] == 496
    C = Opal.from_json(W, calibration="classic")
    for m in (M, C):   # k = 0: identical to the classic calibration (MID; MIN for CRISPRi)
        m.calibrate(None); assert np.array_equal(m.predict(X), X.MID.values)
        m.calibrate(None, technology="CRISPRi"); assert np.array_equal(m.predict(X), np.minimum(X.sa, X.sb).values)
    Xc, Xe = X.iloc[:30], X.iloc[30:]
    M.calibrate(Xc); C.calibrate(Xc); pm, pc = M.predict(Xe), C.predict(Xe); tm, tc = np.mean((pm - Xe.y) ** 2), np.mean((pc - Xe.y) ** 2)
    assert M.kappa == 3.0 and tm < tc, (tm, tc)                  # robust calibration resists the 5 outliers
    lo, hi = M.interval(Xe); assert np.all(lo <= pm) and np.all(pm <= hi)
    E = OpalEnsemble.from_json([W] + sorted(glob.glob(os.path.join(WEIGHTS_DIR, "ensemble", "*.json"))), tukey=None)
    assert E.n_params()["members"] == 5 and E.n_params()["total"] == 5 * 496
    E.calibrate(None); assert np.array_equal(E.predict(X), X.MID.values)
    E1 = OpalEnsemble([Opal.from_json(W, tukey=None)]); E1.calibrate(Xc); assert np.array_equal(E1.predict(Xe), pm)   # 1-member ensemble == single model
    print("no-Tukey checks PASS", dict(robust_mse=round(float(tm), 4), classic_mse=round(float(tc), 4)))

def test_robust_with_tukey():
    assert TUKEY_C == 4.685
    WJ = json.load(open(W))
    REF22 = os.path.join(HERE, "tests", "fixtures", "reference_robust_calibration.py")    # frozen no-Tukey reference implementation (sha256 next to it; its class keeps an older name)
    spec = importlib.util.spec_from_file_location("fs22", REF22); fs22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs22)
    assert WJ["crispri_labs"] == ["HORLBECK18", "SPIDR25"] and "DU17" not in WJ["labs"] and len(WJ["crispri_mu"]) == 5
    rng = np.random.default_rng(0); n = 400
    D = pd.DataFrame(dict(lab="T", key=[f"k{i}" for i in range(n)], a=[f"G{i%60}" for i in range(n)], b=[f"H{i%70}" for i in range(n)], sa=rng.normal(-0.3, 0.5, n), sb=rng.normal(-0.3, 0.5, n)))
    X = add_basic(D); X["gbm"] = X.MID + rng.normal(0, 0.05, n); X["y"] = 0.9 * X.lo + 0.4 * X.hi + rng.normal(0, 0.1, n)
    X.loc[:4, "y"] += 3.0   # five gross outliers among the measured pairs
    Xc, Xe = X.iloc[:30], X.iloc[30:]
    M = Opal.from_json(W); assert M.calibration == "robust" and M.tukey == TUKEY_C and M.crispri_centre is False and M.n_params()["total"] == 496
    OFF = Opal.from_json(W, tukey=None); R22 = fs22.OpalV2.from_json(W)          # the frozen reference reads the same weights file (extra keys ignored)
    C = Opal.from_json(W, calibration="classic"); C22 = fs22.OpalV2.from_json(W, calibration="classic")
    for tech in (None, "CRISPRi", "KO"):
        for m in (M, OFF, C, Opal.from_json(W, crispri_centre=True)):
            m.calibrate(None, technology=tech); assert np.array_equal(m.predict(X), np.minimum(X.sa, X.sb).values if tech == "CRISPRi" else X.MID.values)
        OFF.calibrate(Xc, technology=tech); R22.calibrate(Xc, technology=tech); assert np.array_equal(OFF.predict(Xe), R22.predict(Xe))
        C.calibrate(Xc, technology=tech); C22.calibrate(Xc, technology=tech); assert np.array_equal(C.predict(Xe), C22.predict(Xe))
        lo1, hi1 = OFF.interval(Xe); lo2, hi2 = R22.interval(Xe); assert np.array_equal(lo1, lo2) and np.array_equal(hi1, hi2)
    M.calibrate(Xc); OFF.calibrate(Xc); tm, to = np.mean((M.predict(Xe) - Xe.y) ** 2), np.mean((OFF.predict(Xe) - Xe.y) ** 2)
    assert tm < to, (tm, to)                                   # Tukey step resists the 5 gross outliers better than without it
    assert M._tkw is not None and M._tkw[:5].max() < np.median(M._tkw[5:])     # the 5 outliers are down-weighted
    X1 = X.copy(); X1["y"] = 0.9 * X1.lo + 0.4 * X1.hi + rng.normal(0, 0.1, n); X1.loc[0, "y"] += 30.0     # one huge outlier: rejected outright
    M.calibrate(X1.iloc[:30]); assert M._tkw[0] <= 0.01 and M.rc[0] == 0 and np.all(M._tkw[1:] > 0.01)    # ... and kept out of the gene-propensity term
    # crispri_centre: KO / unknown lines untouched; CRISPRi lines use crispri_mu
    CC = Opal.from_json(W, crispri_centre=True)
    for tech in (None, "KO"):
        CC.calibrate(Xc, technology=tech); M.calibrate(Xc, technology=tech); assert np.array_equal(CC.predict(Xe), M.predict(Xe))
    CC.calibrate(Xc, technology="CRISPRi"); M.calibrate(Xc, technology="CRISPRi"); assert not np.allclose(CC.predict(Xe), M.predict(Xe))
    assert np.allclose(CC._mu_now(), WJ["crispri_mu"])
    try: Opal.from_json(os.path.join(WEIGHTS_DIR, "ensemble", "opal-fewshot-seed1.json"), crispri_centre=True).calibrate(Xc, technology="CRISPRi"); raise AssertionError
    except ValueError: pass                                  # ensemble members carry no crispri_mu: the flag is refused, not silently ignored
    E = OpalEnsemble.from_json([W] + sorted(glob.glob(os.path.join(WEIGHTS_DIR, "ensemble", "*.json"))))
    assert E.n_params()["total"] == 5 * 496; E.calibrate(None); assert np.array_equal(E.predict(X), X.MID.values)
    E1 = OpalEnsemble([Opal.from_json(W)]); E1.calibrate(Xc); M.calibrate(Xc, technology=None); assert np.array_equal(E1.predict(Xe), M.predict(Xe))
    print("tukey checks PASS", dict(tukey_mse=round(float(tm), 4), tukey_off_mse=round(float(to), 4)))


def _parity_case(seed):
    rng = np.random.default_rng(seed)
    n = 120
    genes = np.array([f"G{i:02d}" for i in range(25)])
    a = rng.choice(genes, n)
    b = rng.choice(genes, n)
    sa = rng.normal(-0.4, 0.35, n)
    sb = rng.normal(-0.4, 0.35, n)
    X = rng.normal(0.0, 0.8, (n, 84))
    X[:, 0] = np.minimum(sa, sb)
    X[:, 1] = np.maximum(sa, sb)
    X[1::7, 4::9] = np.nan
    y = 0.85 * X[:, 0] + 0.72 * X[:, 1] + rng.normal(0.0, 0.15, n)
    y[0] += 3.5
    return X, pd.DataFrame(dict(a=a, b=b, sa=sa, sb=sb, y=y))


def test_default_weights():
    weights = Path(DEFAULT).read_bytes()
    artifact = json.loads(weights)
    fixture = json.loads((Path(HERE) / "tests/fixtures/parity_fixture.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(weights).hexdigest() == fixture["weights_sha256"]
    assert artifact["format"] == DEFAULT_FORMAT
    assert len(artifact["trees"]) == 7
    assert len(DEFAULT_BUILTIN) == 17 and len(EXTERNAL_FEATURES) == 67
    assert len(artifact["features"]) == 84
    assert set(artifact["features"]) == set(DEFAULT_BUILTIN) | set(EXTERNAL_FEATURES)
    excluded = {"ABBVIE25", "KLINGBEIL24", "SCHEMATIC25", "DU17", "HAN17", "PARPI25", "RAS+", "ChemoGenix"}
    assert len(set(artifact["training_labs"])) == 16
    assert excluded.isdisjoint(artifact["training_labs"])
    assert artifact["excluded_labs"] == ["DU17"]

    model = Opal.from_json(DEFAULT)
    assert isinstance(model, OpalFewShot)
    assert model.tukey == TUKEY_C and model.calibration == "robust"
    assert model.n_params()["features"] == 84
    X, screen = _parity_case(fixture["seed"])
    assert artifact["features"][:2] == ["lo", "hi"]
    raw = default_predict_epistasis(artifact, X, center=False)
    np.testing.assert_allclose(raw[:10], fixture["e_raw_head"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(raw.sum(), fixture["e_raw_sum"], rtol=0, atol=1e-8)
    D = add_basic(screen)
    D["e_c"] = default_predict_epistasis(artifact, X)
    np.testing.assert_allclose(D.e_c.iloc[:10], fixture["e_centered_head"], rtol=0, atol=1e-8)
    D["ADD"] = D.lo + D.hi
    D["para_frac"] = fixture["para_frac"]
    selected_noise = []

    def record_noise(*args):
        result = fit(*args)
        selected_noise.append(result[1])
        return result

    fit = fewshot._default_bma
    for tech, ks in (("KO", (0, 5, 10, 20, 50)), ("CRISPRi", (20,))):
        for k in ks:
            selected_noise.clear()
            model.calibrate(D.iloc[:k], technology=tech)
            with patch.object(fewshot, "_default_bma", side_effect=record_noise):
                actual = model.predict(D.iloc[k:])
            expected = fixture["predictions"][tech][str(k)]
            np.testing.assert_allclose(actual[:10], expected["head"], rtol=0, atol=1e-8)
            if k:
                np.testing.assert_allclose(selected_noise[-1], expected["s2"], rtol=0, atol=1e-8)

    for k in (0, 1):
        model.calibrate(D.iloc[:k])
        with pytest.raises(ValueError, match="k >= 2"):
            model.interval(D.iloc[k:])
    for k in (2, 20):
        model.calibrate(D.iloc[:k])
        test = D.iloc[k:]
        pred = model.predict(test)
        lo, hi = model.interval(test)
        assert np.isfinite(lo).all() and np.isfinite(hi).all()
        assert (lo < pred).all() and (pred < hi).all()
        scores = model.strong_negative_score(test)
        assert (0 < scores).all() and (scores <= 1).all()

    for kwargs in (dict(calibration="classic"), dict(crispri_centre=True), dict(tukey=None)):
        with pytest.raises(ValueError):
            Opal.from_json(DEFAULT, **kwargs)


def test_default_zero_shot_gate():
    model = Opal.from_json(DEFAULT).calibrate(None)
    symmetric = np.linspace(-1.0, 1.0, 101)
    depletion = -np.linspace(0.0, 2.0, 101) ** 2
    epi = np.sin(np.arange(len(symmetric)))
    centered = epi - epi.mean()
    for scores in (symmetric, depletion):
        for scale, shift in ((1, 0), (-1, 0), (1, 1.5), (3, 0)):
            singles = scale * scores + shift
            D = add_basic(pd.DataFrame(dict(a="A", b="B", sa=singles, sb=singles, y=singles)))
            D["ADD"] = D.lo + D.hi
            D["e_c"] = epi
            D["para_frac"] = 0.0
            mid = D.MID.to_numpy()
            q05, q95 = np.percentile(mid, [5, 95])
            pred = model.predict(D)
            if mid.mean() < -0.40 * mid.std() and q05 + q95 < 0:
                assert scores is depletion and scale > 0 and shift == 0
                gain = min(0.25 * max(model.st["gen_mu_e"][4], 0), 0.03 * mid.std() / centered.std())
                assert gain > 0
                np.testing.assert_array_equal(pred, mid + gain * centered)
            else:
                np.testing.assert_array_equal(pred, mid)


def test_default_featurize_and_external_fallback():
    from opal.depmap import DepMapFeatures

    rng = np.random.default_rng(3)
    genes = [f"G{i:02d}" for i in range(25)]
    dm = DepMapFeatures(rng.normal(size=(60, 25)), genes, genes[:3])
    _, D = _parity_case(20261226)
    D = D.loc[D.a != D.b].reset_index(drop=True)
    D.loc[20:, "y"] = np.nan
    D["key"] = np.where(D.a < D.b, D.a + "|" + D.b, D.b + "|" + D.a)
    keys = pd.Index(D.key.unique())
    priors = pd.DataFrame({"string": 0.0, "para_id": 0.0}, index=keys)
    priors.loc[keys[:10], "para_id"] = 25.0

    model = Opal.from_json(DEFAULT)
    X = model.featurize(D, priors, depmap=dm)
    assert abs(X.e_c.mean()) < 1e-12
    assert set(model.features) <= set(X.columns)
    assert (X[EXTERNAL_FEATURES] == 0.0).all().all()
    assert 0 < X.par20.mean() < 1
    assert (X.para_frac == X.par20.mean()).all()

    external = pd.DataFrame({"gn_loeuf_lo": 0.5, "corum_any": 1.0, "unknown_column": 9.0}, index=keys[:10])
    external.loc[keys[0], "gn_loeuf_lo"] = np.nan
    X2 = model.featurize(D, priors, depmap=dm, external=external)
    np.testing.assert_array_equal(X2.corum_any, X2.key.isin(external.index).astype(float))
    np.testing.assert_array_equal(X2.gn_loeuf_lo, 0.5 * X2.key.isin(keys[1:10]))
    assert "unknown_column" not in X2
    assert not np.allclose(X.e_c, X2.e_c)
    with pytest.raises(ValueError, match="need depmap"):
        model.featurize(D, priors)
    model.calibrate(X[X.y.notna()])
    pred = model.predict(X[X.y.isna()])
    assert np.isfinite(pred).all() and len(pred) == X.y.isna().sum()
    assert "sklearn" not in sys.modules and "lightgbm" not in sys.modules


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, Path(HERE) / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_external_builder_without_inputs(tmp_path):
    builder = load_tool("build_c8_features")
    pairs = pd.DataFrame({"a": ["G2 ", "g1", "G3"], "b": ["g1", "G2", "G1"]})
    features = builder.build_all_67(pairs, tmp_path / "raw", tmp_path / "embeddings")
    assert features.index.name == "key"
    assert features.index.tolist() == ["G1|G2", "G1|G3"]
    assert len(EXTERNAL_FEATURES) == 67
    assert features.columns.tolist() == EXTERNAL_FEATURES
    np.testing.assert_array_equal(features.to_numpy(), 0.0)


def test_external_builder_reads_release_cache_schema(tmp_path):
    from opal.depmap import CACHE_NAME, DepMapFeatures

    builder = load_tool("build_c8_features")
    rng = np.random.default_rng(21)
    cache = DepMapFeatures(rng.normal(size=(60, 24)), [f"G{i}" for i in range(24)], ["G0"])
    cache.save_cache(tmp_path / CACHE_NAME)
    expression_file = tmp_path / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    effect_file = tmp_path / "CRISPRGeneEffect.csv"
    expression = pd.DataFrame({"G0": [0., 1., 2.], "G1": [2., 1., 0.], "G2": [0., 0., 1.]},
                              index=["line1", "line2", "line3"])
    expression.to_csv(expression_file)
    expression.to_csv(effect_file)
    pairs = pd.DataFrame({"a": ["G0", "G0", "G0"], "b": ["G1", "G2", "MISSING"]})
    features = builder.build_all_67(pairs, tmp_path)
    assert np.isfinite(features.to_numpy()).all()
    assert features.loc["G0|G1", "dm_abs_pcor"] > 0.0
    assert features.loc["G0|G1", "expr_coexp"] == pytest.approx(-1.0)
    np.testing.assert_array_equal(features.loc["G0|MISSING"].to_numpy(), 0.0)
    chunked = builder._chunked
    with patch.object(builder, "_chunked", lambda fn, n: chunked(fn, n, chunk=1)):
        pd.testing.assert_frame_equal(builder.build_all_67(pairs, tmp_path), features)
    expression.set_axis(["other1", "other2", "other3"]).to_csv(effect_file)
    with pytest.raises(ValueError, match="no matching cell-line IDs"):
        builder.build_all_67(pairs, tmp_path)


def test_external_builder_accepts_both_genept_files(tmp_path):
    import pickle

    builder = load_tool("build_c8_features")
    assert builder.find_genept(tmp_path) is None
    rng = np.random.default_rng(5)
    genes = [f"G{i}" for i in range(40)]
    vectors = {g: rng.normal(size=16).tolist() for g in genes}
    pairs = pd.DataFrame({"a": genes[:20], "b": genes[20:]})
    results = {}
    for name in ("GenePT_gene_embedding_ada_text.pickle", "GPT_3_5_gene_embeddings.pickle"):
        folder = tmp_path / name.split(".")[0]
        (folder / "genept").mkdir(parents=True)
        with open(folder / "genept" / name, "wb") as handle:
            pickle.dump(vectors, handle)
        assert builder.find_genept(folder) == str(folder / "genept" / name)
        results[name] = builder.build_all_67(pairs, tmp_path / "raw", folder)
    a, b = results.values()
    assert np.abs(a["genept_cos"].to_numpy()).sum() > 0.0
    pd.testing.assert_frame_equal(a, b)
    both = tmp_path / "both"
    (both / "genept").mkdir(parents=True)
    for name in builder.GENEPT_FILES:
        (both / "genept" / name).write_bytes(b"")
    assert builder.find_genept(both).endswith("GPT_3_5_gene_embeddings.pickle")


def test_release_trainer_cohort():
    with patch.dict(sys.modules, {"sklearn": None, "lightgbm": None}):
        trainer = load_tool("train_c8")

    art = json.loads(Path(DEFAULT).read_text(encoding="utf-8")); training_labs = art["training_labs"]
    cal = art["calibration"]   # the trainer must export the constants the shipped weights carry
    assert (trainer.K0_GAIN_MULT, trainer.K0_SD_CAP, trainer.K0_DEPL_MARGIN) == (cal["k0_gain_mult"], cal["k0_sd_cap"], cal["k0_depl_margin"])
    assert (list(trainer.ROBUST_TAU), list(trainer.ROBUST_S2)) == (cal["robust_tau"], cal["robust_s2"])
    audit = load_tool("check_release")
    assert len(set(trainer.EXPECTED_CLEAN16)) == 16
    assert trainer.EXPECTED_CLEAN16 == training_labs
    assert trainer.RESTRICTED_LABS == audit.RESTRICTED_LABS
    assert set(training_labs).isdisjoint(trainer.RESTRICTED_LABS)


def test_release_check_rejects_modified_fewshot_weights(tmp_path):
    audit = load_tool("check_release")
    weights = tmp_path / audit.FEWSHOT_WEIGHTS_DIR
    weights.mkdir(parents=True)
    lock = Path("docs/replication/recorded_results/FROZEN_C8.sha256")
    (tmp_path / lock).parent.mkdir(parents=True)
    (tmp_path / lock).write_bytes((Path(HERE) / lock).read_bytes())
    promoted = tmp_path / audit.FEWSHOT_WEIGHTS
    promoted.write_bytes(Path(DEFAULT).read_bytes())
    with patch.object(audit, "ROOT", tmp_path):
        assert audit.check_weights() == 1
        promoted.write_bytes(promoted.read_bytes() + b" ")
        with pytest.raises(ValueError, match="does not match FROZEN_C8.sha256"):
            audit.check_weights()


def test_release_check_rejects_weights_inside_the_package(tmp_path):
    """The wheel ships no weights. A weights file under src/ is a packaging regression."""
    audit = load_tool("check_release")
    (tmp_path / audit.FEWSHOT_WEIGHTS_DIR).mkdir(parents=True)
    lock = Path("docs/replication/recorded_results/FROZEN_C8.sha256")
    (tmp_path / lock).parent.mkdir(parents=True)
    (tmp_path / lock).write_bytes((Path(HERE) / lock).read_bytes())
    (tmp_path / audit.FEWSHOT_WEIGHTS).write_bytes(Path(DEFAULT).read_bytes())
    stowaway = tmp_path / "src" / "weights" / "default.json"
    stowaway.parent.mkdir(parents=True)
    stowaway.write_bytes(Path(DEFAULT).read_bytes())
    with patch.object(audit, "ROOT", tmp_path):
        with pytest.raises(ValueError, match="must not ship inside the package"):
            audit.check_weights()


def test_release_artifact_allowlist(tmp_path, monkeypatch):
    audit = load_tool("check_release")
    version = audit.check_version()
    wheel = tmp_path / f"opal_research-{version}-py3-none-any.whl"
    sdist = tmp_path / f"opal_research-{version}.tar.gz"
    for package in (wheel, sdist):
        package.touch()
    monkeypatch.setattr(audit, "check_package", lambda path, version: 1)
    assert set(audit.check_artifacts(tmp_path, version)) == {wheel.name, sdist.name}

    for name in ("notes.md", "screen.csv", "archive.zip", "README.txt", "wrong.whl"):
        extra = tmp_path / name
        extra.touch()
        with pytest.raises(ValueError, match="Unexpected release artifact"):
            audit.check_artifacts(tmp_path, version)
        extra.unlink()
    (tmp_path / wheel.name).unlink()
    with pytest.raises(ValueError, match="Missing release artifacts"):
        audit.check_artifacts(tmp_path, version)
    wheel.touch()

    cache = tmp_path / audit.CACHE_NAME
    payload = b"test cache"
    monkeypatch.setattr(audit, "CACHE_SHA256", hashlib.sha256(payload).hexdigest())
    cache.write_bytes(payload)
    assert set(audit.check_artifacts(tmp_path, version)) == {wheel.name, sdist.name}
    cache.write_bytes(b"wrong cache")
    with pytest.raises(ValueError, match="Altered data file"):
        audit.check_artifacts(tmp_path, version)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("labs", [], "at least one training lab"),
    ("labs", "HORLBECK18", "list of lab IDs"),
    ("labs", ["HORLBECK18", "HORLBECK18"], "duplicate lab IDs"),
    ("labs", ["DU17"], "restricted training labs"),
    ("crispri_labs", ["du17"], "restricted training labs"),
    ("crispri_labs", ["SPIDR25"], "nonempty subset"),
    ("meta", {"trained_on": ["DU17"]}, "restricted training labs"),
    ("meta", {"trained_on": ["SPIDR25"]}, "must match labs"),
    ("meta", {"excluded": ["HORLBECK18"]}, "also lists training labs"),
    ("meta", [], "meta must be a JSON object"),
    ("crispri_mu", [0.1], "requires crispri_labs provenance"),
])
def test_release_rejects_invalid_baseline_provenance(field, value, error):
    audit = load_tool("check_release")
    data = {"format": audit.BASELINE_FORMAT, "labs": ["HORLBECK18"],
            "meta": {"trained_on": ["HORLBECK18"], "excluded": ["DU17"]}}
    audit.check_training_provenance(data)
    data[field] = value
    with pytest.raises(ValueError, match=error):
        audit.check_training_provenance(data)


def test_release_ensemble_provenance():
    audit = load_tool("check_release")
    data = {"format": audit.DEFAULT_FORMAT, "excluded_labs": ["DU17"]}
    with pytest.raises(ValueError, match="training_labs must record"):
        audit.check_training_provenance(data)
    data["training_labs"] = ["HORLBECK18"]
    audit.check_training_provenance(data)
    data["labs"] = ["SPIDR25"]
    with pytest.raises(ValueError, match="labs must match training_labs"):
        audit.check_training_provenance(data)


@pytest.fixture
def bench_adapter():
    from unittest.mock import Mock

    screen = pd.DataFrame({"lab": ["test"], "key": ["A|B"], "ADD": [2.]})
    data = SimpleNamespace(load_pairs=Mock(return_value=screen), load_priors=lambda _: screen,
                           calibration_mask=lambda _: [True], gene_split_rows=lambda _: screen.iloc[:0],
                           gene_split_train_mask=None, K_FEWSHOT=20)
    spec = importlib.util.spec_from_file_location("opal.bench_adapter", Path(HERE) / "src" / "bench_adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"opal_bench.data": data}), patch.dict(os.environ), patch.object(sys, "path", sys.path.copy()):
        spec.loader.exec_module(adapter)
    model = SimpleNamespace(fit=lambda *args: model, predict=lambda *args, **kwargs: [1.],
                            fewshot_alpha=lambda *args: 0.5, alpha=lambda _: 0.5, lam=0, am=SimpleNamespace(a0=0.5),
                            m=1, corr="none", cols=[], beta=[], corr_scores={}, lam_scores={}, n_params=dict)
    adapter.ZeroShot = lambda: model
    adapter.lab_features = lambda _: None
    return adapter


@pytest.mark.parametrize("name", ["preds.csv", "preds.CSV", "preds"])
def test_bench_adapter_writes_distinct_sibling_outputs(tmp_path, bench_adapter, name):
    parent = tmp_path / "run.csv"
    parent.mkdir()
    output = parent / name
    bench_adapter.main(["--out", str(output)])
    assert pd.read_csv(output)["task"].tolist() == ["a", "c", "a_fs20"]
    report = json.loads((parent / "preds_decisions.json").read_text(encoding="utf-8"))
    assert report["decisions"]["test"]["alpha_target"] == 0.5


def test_bench_adapter_rejects_aliased_outputs_before_writing(tmp_path, bench_adapter):
    output = tmp_path / "preds.csv"
    output.write_bytes(b"original")
    try:
        (tmp_path / "preds_decisions.json").hardlink_to(output)
    except OSError as error:
        if getattr(error, "winerror", None) in (1, 50):  # Invalid function or unsupported operation.
            pytest.skip("temporary filesystem does not support hard links")
        raise
    with pytest.raises(SystemExit) as exc:
        bench_adapter.main(["--out", str(output)])
    assert exc.value.code == 2
    assert output.read_bytes() == b"original"
    bench_adapter.load_pairs.assert_not_called()


@pytest.mark.parametrize("args", [("main.py", "check"), ("examples/quickstart.py",)])
@pytest.mark.parametrize("corrupt", [False, True], ids=["missing", "mismatch"])
def test_cache_error_is_actionable(tmp_path, args, corrupt):
    path = tmp_path / "cache.npz"
    if corrupt:
        path.write_bytes(b"corrupt cache")
    result = subprocess.run(
        [sys.executable, *args], cwd=HERE, capture_output=True, text=True,
        env={**os.environ, "OPAL_DEPMAP_CACHE": str(path)},
    )
    assert result.returncode == 1
    assert ("SHA-256 mismatch" if corrupt else "DepMap cache not found") in result.stderr
    assert str(path) in result.stderr
    assert "v2 GitHub release assets" in result.stderr
    assert "78,067,508 bytes" in result.stderr
    assert "c9a66d8ce7af29823a9b4b142e6273c3138683c6ddd6b42cfa3815c67c7fb463" in result.stderr
    assert "OPAL_DEPMAP_CACHE" in result.stderr
    assert "python tools/build_depmap_cache.py DEPMAP_DIR OUT.npz" in result.stderr
    assert "Traceback" not in result.stderr + result.stdout


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
