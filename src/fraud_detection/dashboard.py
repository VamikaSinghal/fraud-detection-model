"""Streamlit demo: score one transaction and see everything the trust layer says about it.

Run: make demo   (or: streamlit run src/fraud_detection/dashboard.py)
"""

import json

import joblib
import pandas as pd
import streamlit as st

from fraud_detection import adversarial, config, narrate
from fraud_detection.explain import explain_rows
from fraud_detection.features import matrix
from fraud_detection.predict import score

PRESETS = {
    "Typical fraud: drain the account": dict(step=250, type="TRANSFER", amount=181_000.0, oldbalanceOrg=181_000.0,
                                             newbalanceOrig=0.0, dest="customer", oldbalanceDest=0.0,
                                             newbalanceDest=0.0),
    "Legit payment to a merchant": dict(step=250, type="PAYMENT", amount=2_450.0, oldbalanceOrg=15_000.0,
                                        newbalanceOrig=12_550.0, dest="merchant", oldbalanceDest=0.0,
                                        newbalanceDest=0.0),
    "Evasion: partial drain, consistent books": dict(step=250, type="TRANSFER", amount=120_000.0,
                                                     oldbalanceOrg=181_000.0, newbalanceOrig=61_000.0,
                                                     dest="customer", oldbalanceDest=50_000.0,
                                                     newbalanceDest=170_000.0),
}
REPORTS = ["results", "tuning", "ablation", "experiments", "robustness", "uncertainty", "calibration", "conformal",
           "drift", "fairness", "threshold_policy", "safety_evals"]


@st.cache_resource
def load_bundle():
    return joblib.load(config.MODELS_DIR / "best.joblib")


def transaction_form(preset: dict) -> pd.DataFrame:
    c1, c2, c3 = st.columns(3)
    with c1:
        typ = st.selectbox("type", ["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"],
                           index=["TRANSFER", "CASH_OUT", "CASH_IN", "PAYMENT", "DEBIT"].index(preset["type"]))
        amount = st.number_input("amount", min_value=0.0, value=preset["amount"], step=100.0)
        step = st.number_input("step (hour index)", min_value=0, value=preset["step"])
    with c2:
        old_org = st.number_input("oldbalanceOrg", min_value=0.0, value=preset["oldbalanceOrg"], step=100.0)
        new_org = st.number_input("newbalanceOrig", min_value=0.0, value=preset["newbalanceOrig"], step=100.0)
        dest = st.radio("destination", ["customer", "merchant"], index=["customer", "merchant"].index(preset["dest"]),
                        horizontal=True)
    with c3:
        old_dest = st.number_input("oldbalanceDest", min_value=0.0, value=preset["oldbalanceDest"], step=100.0)
        new_dest = st.number_input("newbalanceDest", min_value=0.0, value=preset["newbalanceDest"], step=100.0)
    return pd.DataFrame([{
        "step": int(step), "type": typ, "amount": amount, "nameOrig": "C1000000001", "oldbalanceOrg": old_org,
        "newbalanceOrig": new_org, "nameDest": ("M" if dest == "merchant" else "C") + "2000000002",
        "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
    }])


def main():
    st.set_page_config(page_title="Fraud detection: trust layer", layout="wide")
    st.title("Fraud detection, with the trust layer attached")
    if not (config.MODELS_DIR / "best.joblib").exists():
        st.error("No trained model. Run `make train && make evaluate && make trust` first.")
        return
    bundle = load_bundle()

    with st.sidebar:
        st.header("Model")
        st.write(f"**{bundle['name']}**")
        st.write(f"threshold (raw score): `{bundle.get('threshold', 0.5):.4f}`")
        st.write("calibrated: " + ("yes" if "calibrator" in bundle else "no"))
        if "review_band" in bundle:
            lo, hi = bundle["review_band"]
            st.write(f"review band: `[{lo:.3f}, {hi:.3f})` on calibrated p")
        if "conformal" in bundle:
            st.write(f"conformal alpha: `{bundle['conformal']['alpha']}`")
        from fraud_detection.lineage import model_fingerprint

        st.write(f"fingerprint: `{model_fingerprint(bundle)}`")
        st.caption(f"Data: {config.data_source()}")

    tab_score, tab_reports = st.tabs(["Score a transaction", "Reports"])

    with tab_score:
        preset_name = st.radio("Preset", list(PRESETS), horizontal=True)
        df = transaction_form(PRESETS[preset_name])
        s = score(df, bundle).iloc[0]
        decision = s["decision"] if "decision" in s else ("fraud" if s["is_fraud_pred"] else "legit")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("raw score", f"{s['fraud_probability']:.4f}")
        m2.metric("calibrated probability", f"{s['calibrated_probability']:.2%}" if "calibrated_probability" in s
                  else "n/a")
        m3.metric("decision", str(decision).upper())
        if "conformal" in bundle:
            from fraud_detection.conformal import _probs
            from fraud_detection.conformal import decide as conformal_decide

            X_cols = bundle["columns"]
            p_cal = _probs(bundle, matrix(bundle, df).reindex(columns=X_cols, fill_value=0))
            m4.metric("conformal set", {"legit": "{legit}", "fraud": "{fraud}", "review": "{legit, fraud}"}[
                str(conformal_decide(p_cal, bundle["conformal"])[0])])
        {"fraud": st.error, "review": st.warning, "legit": st.success}[str(decision)](
            {"fraud": "Auto-block band.", "review": "Uncertain: routed to a human reviewer.",
             "legit": "Auto-allow band."}[str(decision)])
        if "is_ood" in s:
            if bool(s["is_ood"]):
                st.warning(f"Out of distribution (novelty score {s['ood_score']:.3f} >= cutoff "
                           f"{bundle['ood']['cutoff']:.3f}): the model has not seen inputs like this, so the decision "
                           "is forced to review whatever the score says.")
            else:
                st.caption(f"In distribution (novelty score {s['ood_score']:.3f}, "
                           f"cutoff {bundle['ood']['cutoff']:.3f}).")

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Why (SHAP, log-odds)")
            ex = explain_rows(bundle, df, top=8)[0]
            reasons = pd.DataFrame(ex["reasons"]).set_index("feature")
            st.bar_chart(reasons["contribution"], horizontal=True)
            st.caption(f"method: {ex['method']}; positive pushes toward fraud")
        with right:
            st.subheader("Case note (template writer)")
            cases = narrate.narrate(df, bundle)
            if cases:
                n = cases[0]["narrative"]
                st.write(n["summary"])
                st.write(f"signals: `{', '.join(n['key_signals'])}`  ·  action: **{n['recommended_action']}**  ·  "
                         f"confidence: {n['confidence']}")
            else:
                st.write("Decision is legit, so no case note is written.")
            st.caption("With ANTHROPIC_API_KEY, `fraud-narrate --llm` writes this with Claude and checks it "
                       "against the facts before accepting it.")

    with tab_score:
        if "calibrator" in bundle and "calibrated_probability" in s:
            with st.expander("Policy: how much does the decision depend on the cost ratio?"):
                st.caption("The threshold on the calibrated probability is 1/(1+r) for a missed fraud costing r false "
                           "alarms. Move r and watch the decision; nothing is retrained.")
                r = st.slider("cost of a missed fraud (false alarm = 1)", 1, 100, int(config.COST_FALSE_NEGATIVE))
                t_r = 1.0 / (1.0 + r)
                p_cal = float(s["calibrated_probability"])
                verdict = "FRAUD" if p_cal >= t_r else "LEGIT"
                st.write(f"threshold {t_r:.3f} vs calibrated probability {p_cal:.3f} -> **{verdict}**")
                pol = config.MODELS_DIR / "policy.json"
                if pol.exists():
                    rows_p = json.loads(pol.read_text())["sweep"]
                    near = min(rows_p, key=lambda x: abs(x["ratio"] - r))
                    st.caption(f"At r = {near['ratio']} on the test split: recall {near['recall']:.2f}, precision "
                               f"{near['precision']:.2f}, alert rate {near['alert_rate']:.2%} (`reports/policy.md`).")
        if str(decision) != "legit":
            with st.expander("Recourse: what is the smallest change that would have passed?"):
                from fraud_detection.counterfactual import MUTABLE, search

                st.caption(f"Greedy search over {', '.join(MUTABLE)} with consistent books (`counterfactual.py`).")
                res = search(bundle, df, bundle.get("threshold", 0.5), max_steps=3, grid=24)
                if bool(res.flipped.iloc[0]):
                    for e in res["edits"].iloc[0]:
                        st.write(f"- `{e['field']}`: {e['from']:,.2f} -> {e['to']:,.2f}")
                    st.write(f"raw score {res.p0.iloc[0]:.3f} -> {res.p_final.iloc[0]:.3f}; distance "
                             f"{res.distance.iloc[0]:.3f}")
                else:
                    st.write("No edit within the search budget flips the decision.")
        with st.expander("Red-team this transaction: what if the fraudster adapts?"):
            st.caption("Each row applies one evasion attack from `adversarial.py` to the transaction above.")
            ens_path = config.MODELS_DIR / "ensemble.joblib"
            ens = joblib.load(ens_path) if ens_path.exists() else None
            rows = []
            rng = __import__("numpy").random.default_rng(0)
            for name, fn in [("as entered", None)] + list(adversarial.ATTACKS.items()):
                attacked = df if fn is None else fn(df, rng).drop(columns=["attack_group"], errors="ignore")
                sc = score(attacked, bundle)
                row = {"attack": name, "raw score (max)": float(sc["fraud_probability"].max()),
                       "decision": str(sc["decision"].iloc[int(sc["fraud_probability"].values.argmax())])
                       if "decision" in sc else "n/a"}
                if ens is not None:
                    Xa = matrix(bundle, attacked).reindex(columns=ens["columns"], fill_value=0)
                    P = __import__("numpy").column_stack([m.predict_proba(Xa)[:, 1] for m in ens["members"]])
                    row["ensemble disagreement (std)"] = float(P.std(1).max())
                rows.append(row)
            st.dataframe(pd.DataFrame(rows).set_index("attack").style.format("{:.4f}", subset=[
                c for c in rows[0] if c not in ("attack", "decision")]), use_container_width=True)

    with tab_reports:
        for name in REPORTS:
            path = config.ROOT / "reports" / f"{name}.md"
            if path.exists():
                with st.expander(name, expanded=(name == "robustness")):
                    st.markdown(path.read_text())
        fig = config.FIGURES_DIR / "robustness.png"
        if fig.exists():
            st.image(str(fig))


if __name__ == "__main__":  # `streamlit run` and AppTest execute this file as __main__; a plain import does not
    main()
