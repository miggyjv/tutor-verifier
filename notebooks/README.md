# Colab notebooks

Run these in Colab. The local controller consumes their saved inference bundles and does not run training cells.

1. `Fidelity_Realistic_Parser_Errors_2000_Colab.ipynb` generates the fidelity annotation pool.
2. `Train_Fidelity_Verifier_Colab.ipynb` trains the original classifier.
3. `Repair_Fidelity_Verifier_Colab.ipynb` compares the original model's scores and edit-based decisions.
4. `Train_Edited_Fidelity_Verifier_Colab.ipynb` trains the text-pair encoder and edit blend.
5. `Fidelity_Phrase_Quantity_Experiments_Colab.ipynb` evaluates phrase and quantity features.
6. `Fidelity_Ranking_Ensemble_Colab.ipynb` runs nested folds and exports the selected policy.

`Evidence_Aware_Math_Tutor_Colab.ipynb` is the earlier Qwen adapter and tutor prototype. The local controller uses the GitHub repo's answer-key math verifier. The labeled CSV currently lives at `ROOT/exports/fidelity_annotation_2000_labeled.csv`. The bundled training notebooks default to that filename.
