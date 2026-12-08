import torch
import botorch
import random
from mitim_tools.opt_tools import OPTtools
from mitim_tools.misc_tools import IOtools
from mitim_tools.misc_tools.LOGtools import printMsg as print
from mitim_tools.misc_tools.CONFIGread import read_verbose_level
from IPython import embed

def optimize_function(fun, optimization_params = {}, writeTrajectory=False):
    print("\t--> BOTORCH optimization techniques used to maximize acquisition")

    # Seeds
    random.seed(fun.seed)
    torch.manual_seed(seed=fun.seed)

    """
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Preparation: Optimizer Options
    ------------------------------
    Options are:
        - q, number of candidates to produce
        - raw_samples, number of random points to evaluate the acquisition function initially, to select
            the best points ("num_restarts" points) to initialize the scipy optimization.
            Note: Only evaluated once, it's fine that it's a large number
        - num_restarts number of starting points for multistart acquisition function optimization
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    
    raw_samples = optimization_params.get("raw_samples",100)
    num_restarts = optimization_params.get("num_restarts",10)
    maxiter = optimization_params.get("maxiter",None)
   
    q = optimization_params.get("keep_best",1)
    sequential_q = optimization_params.get("sequential_q",True) # Not really relevant for q=1, but recommendation from BoTorch team for q>1
    
    options = {
        "sample_around_best": True,
        "seed": fun.seed,
    }

    if maxiter is not None:
        options["maxiter"] = maxiter

    # Memory: score the raw samples (init_batch_limit) and optimize the restarts (batch_limit) in chunks
    # of this size instead of all at once (BoTorch's default). Absent/None = BoTorch default.
    for key in ("batch_limit", "init_batch_limit"):
        if optimization_params.get(key) is not None:
            options[key] = optimization_params[key]

    # Starting batches for joint (sequential_q = False) q-batch optimization: None = BoTorch's random batches,
    # "good" = batches built from the best single points (good_starting_batches below)
    joint_init = optimization_params.get("joint_init", None)

    """
	~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
	Optimization
	~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
	"""

    fun_opt = fun.evaluators["acq_function"]

    acq_evaluated = []
    if writeTrajectory:
        class CustomFunctionWrapper:
            def __init__(self, func, eval_list):
                self.func = func
                self.eval_list = eval_list

            def __call__(self, x, *args, **kwargs):
                f = self.func(x, *args, **kwargs)
                self.eval_list.append(f.max().item())
                return f

        fun_opt = CustomFunctionWrapper(fun_opt, acq_evaluated)

    seq_message = f'({"sequential" if sequential_q else "joint"}) ' if q>1 else ''
    print(f"\t\t- Optimizing using optimize_acqf: {q = } {seq_message}, {num_restarts = }, {raw_samples = }")

    with IOtools.timer(name = "\n\t- Optimization"):
        if (q > 1) and (not sequential_q) and (joint_init == "good"):
            batch_initial_conditions = good_starting_batches(
                fun,
                fun_opt,
                q,
                n_batches=num_restarts,
                n_singles=optimization_params.get("joint_init_singles") or raw_samples,
                pool_size=optimization_params.get("joint_init_pool") or 16 * q,
                min_dist=optimization_params.get("joint_init_min_dist") or 0.05,
                chunk=options.get("init_batch_limit") or 64,
            )
            x_opt, _ = botorch.optim.optimize_acqf(
                acq_function=fun_opt,
                bounds=fun.bounds_mod,
                q=q,
                sequential=False,
                num_restarts=num_restarts,
                batch_initial_conditions=batch_initial_conditions,
                options=options,
            )
        else:
            x_opt, _ = botorch.optim.optimize_acqf(
                acq_function=fun_opt,
                bounds=fun.bounds_mod,
                raw_samples=raw_samples,
                q=q,
                sequential=sequential_q,
                num_restarts=num_restarts,
                options=options,
            )

    acq_evaluated = torch.Tensor(acq_evaluated)

    """
	~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
	Post-processing
	~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
	"""

    x_opt = x_opt.flatten(start_dim=0, end_dim=-2) if len(x_opt.shape) > 2 else ( x_opt.unsqueeze(0) if len(x_opt.shape) == 1 else x_opt )

    # Summarize
    y_res = OPTtools.summarizeSituation(fun.xGuesses, fun, x_opt)

    # Order points them
    x_opt, y_res, _, indeces = OPTtools.pointsOperation_order(x_opt, y_res, None, fun)

    # Provide numZ index to track where this solution came from
    numZ = 3
    z_opt = torch.ones(x_opt.shape[0]).to(fun.stepSettings["dfT"]) * numZ

    return x_opt, y_res, z_opt, acq_evaluated


def good_starting_batches(fun, acq_function, q, n_batches, n_singles, pool_size, min_dist, chunk=64, n_best_train=50, n_near_each=20):
    """
    Starting batches for joint q-batch optimization (joint_init: "good"). Random starting batches of q points are
    mostly poor for large q (the joint search cannot repair them all), so:
      1. Score single points (q = 1): n_singles Sobol points in the bounds, plus n_near_each points scattered (5% of
         each range) around each of the n_best_train training points with the best objective at the GP mean.
      2. Keep the best pool_size.
      3. Build n_batches batches of q pool points each, picked in a random order that favours better points
         (Gumbel-perturbed scores), skipping points closer than min_dist (in units of each bound range) to a point
         already in that batch; if not enough are far enough apart, fill with the next best.
    Returns a tensor (n_batches, q, dim) for optimize_acqf(batch_initial_conditions=...).
    """
    bounds = fun.bounds_mod
    lo, hi = bounds[0], bounds[1]
    x_train = fun.evaluators["GP"].train_X.to(bounds)

    # 1. Candidate single points
    sobol = botorch.utils.sampling.draw_sobol_samples(bounds, n=n_singles, q=1, seed=fun.seed).squeeze(1)
    with torch.no_grad():
        y_train = fun.evaluators["residual_function"](x_train)  # objective at the GP mean (higher = better)
    y_train = y_train.reshape(x_train.shape[0], -1).mean(dim=-1)  # one value per point, whatever the output shape
    best_train = x_train[y_train.argsort(descending=True)[:n_best_train]]
    generator = torch.Generator(device=bounds.device).manual_seed(fun.seed)
    near = best_train.repeat(n_near_each, 1)
    near = near + 0.05 * (hi - lo) * torch.randn(near.shape, generator=generator, device=bounds.device, dtype=bounds.dtype)
    candidates = torch.cat((sobol, torch.max(torch.min(near, hi), lo)))

    # 2. Score one at a time (q = 1), in chunks to limit memory, and keep the best pool_size
    with torch.no_grad():
        values = torch.cat([acq_function(c.unsqueeze(1)) for c in candidates.split(chunk)])
    order = values.argsort(descending=True)[:pool_size]
    pool, pool_values = candidates[order], values[order]
    pool_norm = (pool - lo) / (hi - lo)

    # 3. Build the starting batches
    batches = []
    for _ in range(n_batches):
        priority = pool_values + torch.distributions.Gumbel(0.0, 1.0).sample(pool_values.shape).to(pool_values)
        ranked = priority.argsort(descending=True).tolist()
        chosen = []
        for i in ranked:
            if all(torch.linalg.norm(pool_norm[i] - pool_norm[c]) >= min_dist for c in chosen):
                chosen.append(i)
            if len(chosen) == q:
                break
        for i in ranked:  # not enough spread-out points: fill ignoring the distance
            if len(chosen) == q:
                break
            if i not in chosen:
                chosen.append(i)
        batches.append(pool[chosen])

    print(f"\t\t- Good starting batches: {candidates.shape[0]} single points scored, pool of {pool.shape[0]} (best single acquisition {pool_values[0]:.4e}, worst in pool {pool_values[-1]:.4e}), {n_batches} batches of {q}")

    return torch.stack(batches)
