# Megafauna extinction: undergraduate project

The data and model are described in [README.md](README.md).

Your job:
1. **Look at the data.**
2. **Fit the model** to the data with simulation-based inference. Use `simulate_conditional` with
   flat sampling through time, and estimate $\tau$ and $\delta$.
3. **Check the model**, both for fit (posterior predictive checks) and for identifiability (can you
   recover known parameters from simulated data?). In particular, could these data tell an extinction
   that happened all at once from one spread over a few thousand years?
