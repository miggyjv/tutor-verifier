# Local verifier weights

For the last ranking notebook run, copy the entire Drive directory

```text
MyDrive/fidelity_realistic_2000_v3/fidelity_verifier/5a1854c854b60159/ranking_ensemble_7f6f923694f5/verifier_bundle/
```

Place it here as `artifacts/fidelity/`. Keep all nested folders and the exported Python files. Install `artifacts/fidelity/requirements.txt` in your virtual environment for that model. The root project requirements suffice for the offline demo and the hosted math verifier.

Other supported exports are the prior ranking or phrase `verifier_bundle/`, edited or repair `verifier_bundle/`, and the initial Colab `model/`. Pass a bundle directory or the run directory holding one unambiguous export. Use model files and Python code from notebook exports you trust.

```bash
tutor-verifier artifacts --fidelity-bundle artifacts/fidelity --score-case examples/pencils_rewrite.json
```

Local artifacts are ignored by Git.
