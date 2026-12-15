# Shared MicroGPT experiments

See [shared integration guide](SHARED_INTEGRATION.md) for Phase 2A, Phase 2B, Phase 3, shared core, and test commands. Historical documentation follows.

# Ehrenfest MicroGPT experiment

Run in VS Code terminal:

```powershell
python -m pip install -r requirements.txt
python run_experiment.py
```

The command trains MicroGPT on simulated Ehrenfest trajectories and creates a four-panel comparison with the exact simulator. Outputs are written to results_N6/training and results_N6/figures. The default settings are N=6, 1000 training updates, 1000 generated trajectories of 100 steps, and a 3000-step occupation trajectory with 300 burn-in steps.

Files: run_experiment.py is the entry point; research.py trains the model; compare_outputs.py generates trajectories and plots; ehrenfest.py supplies the exact simulator and theory. No Value implementation is required.

Additional figures: transition_probabilities.png compares predicted upward transitions with Ehrenfest probabilities; training_loss.png shows validation NLL every 100 updates. The transition plot uses validation trajectories and records state counts in transition_probabilities.json.

