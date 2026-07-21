#4 biến thể
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
import time, os

# =========================================================================
# BAN FIX LOI "init population" + WARM-START DE (dung C khop pha AO)
# TICH HOP 4 BIEN THE DIFFERENTIAL EVOLUTION: 
# best1bin, rand1bin, best2bin, rand2bin
# =========================================================================

# Tong thoi gian chay phu thuoc vao so luong bien the DE. Voi 4 bien the,
# thoi gian moi vong lap tang gap doi. 
# De chay xong trong 2 - 3 tieng, dat REALIZATIONS khoang 200 - 300.
REALIZATIONS = 200

DE_MAXITER = 80
DE_POP_MULT = 6      # Kich thuoc quan the = max(20, 6 * N)
DE_TOL = 1e-3

CHECKPOINT_DIR = "checkpoints_seeded"
OUT_PNG = "irs_results_9curves.png"
OUT_NPZ = "irs_results_9curves.npz"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ========================================================
# --- 1. THAM SO VAT LY HE THONG & CO SO -----------------
# ========================================================
F_C = 2.4e9
OMEGA = 2 * np.pi * F_C
Z_0 = 377.0

BETA_MIN = 0.2
K_PARAM = 1.6
PHI_PARAM = 0.43 * np.pi

def get_beta(theta):
    return (1 - BETA_MIN) * ((np.sin(theta - PHI_PARAM) + 1) / 2) ** K_PARAM + BETA_MIN

# ========================================================
# --- 2. MO HINH TRO KHANG (HW) --------------------------
# ========================================================
def calc_reflection_coefficient(L1, L2, C, R):
    Z_C = 1 / (1j * OMEGA * C)
    Z_L1 = 1j * OMEGA * L1
    Z_L2 = 1j * OMEGA * L2
    Z_parallel = Z_L2 + Z_C + R
    Z_n = (Z_L1 * Z_parallel) / (Z_L1 + Z_parallel)
    return (Z_n - Z_0) / (Z_n + Z_0)

def calc_reflection_coefficient_vec(L1, L2, C, R):
    return calc_reflection_coefficient(L1, L2, C, R)

def get_C_from_theta(theta_array, L1=2.5e-9, L2=0.7e-9, R=1.0, C_lo=0.1, C_hi=5.0):
    C_grid = np.linspace(C_lo, C_hi, 4000) * 1e-12
    v_grid = calc_reflection_coefficient(L1, L2, C_grid, R)
    phase_grid = np.angle(v_grid)
    C_init = np.zeros_like(theta_array)
    for i, th in enumerate(theta_array):
        idx = np.argmin(np.abs(np.angle(np.exp(1j * phase_grid) * np.exp(-1j * th))))
        C_init[i] = C_grid[idx] * 1e12
    return C_init

# ========================================================
# --- 3. DE VECTOR HOA + WARM START ----------------------
# ========================================================
def make_bounds(N):
    return (
        [(1.5, 3.5)] * N +   # L1 (nH)
        [(0.3, 1.2)] * N +   # L2 (nH)
        [(0.1, 5.0)] * N +   # C  (pF)
        [(0.05, 2.0)] * N    # R  (Ohm)
    )

def de_hardware_objective_vec(x, Phi_mat, h_d_flat, N):
    L1 = x[0:N, :] * 1e-9
    L2 = x[N:2 * N, :] * 1e-9
    C = x[2 * N:3 * N, :] * 1e-12
    R = x[3 * N:4 * N, :]
    v = calc_reflection_coefficient_vec(L1, L2, C, R)   
    eff = v.conj().T @ Phi_mat                            
    eff = eff + h_d_flat.conj()[None, :]
    gain = np.sum(np.abs(eff) ** 2, axis=1)                
    return -gain

def build_seed_population(theta_seed, N, bounds, S, jitter_frac=0.08, rng=None):
    rng = rng or np.random.default_rng()
    D = 4 * N
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    C_lo, C_hi = bounds[2 * N][0], bounds[2 * N][1]

    C_seed = get_C_from_theta(theta_seed, L1=2.5e-9, L2=0.7e-9, R=1.0, C_lo=C_lo, C_hi=C_hi)
    seed_row = np.concatenate([np.full(N, 2.5), np.full(N, 0.7), C_seed, np.full(N, 1.0)])
    seed_row = np.clip(seed_row, lo, hi)

    pop = np.zeros((S, D))
    pop[0] = seed_row
    n_jitter = max(1, S // 3)
    for i in range(1, 1 + n_jitter):
        noise = rng.normal(0, jitter_frac * (hi - lo))
        pop[i] = np.clip(seed_row + noise, lo, hi)
    for i in range(1 + n_jitter, S):
        pop[i] = lo + rng.random(D) * (hi - lo)
    return pop

def optimize_hardware_de(h_d, h_r, G, theta_seed, strategy='best1bin'):
    N = len(h_r)
    Phi_mat = np.diag(h_r.flatten().conj()) @ G
    h_d_flat = h_d.flatten()
    bounds = make_bounds(N)
    S = max(20, DE_POP_MULT * N)

    init_pop = build_seed_population(theta_seed, N, bounds, S)

    result = differential_evolution(
        de_hardware_objective_vec, bounds, args=(Phi_mat, h_d_flat, N),
        strategy=strategy, maxiter=DE_MAXITER, tol=DE_TOL,
        mutation=(0.4, 1.0), recombination=0.7, polish=True,
        init=init_pop, vectorized=True, updating='deferred', disp=False,
    )

    x_opt = result.x
    return calc_reflection_coefficient(
        x_opt[0:N] * 1e-9, x_opt[N:2 * N] * 1e-9, x_opt[2 * N:3 * N] * 1e-12, x_opt[3 * N:4 * N]
    )

# ========================================================
# --- 4. THUAT TOAN AO -----------------------------------
# ========================================================
def f_objective_element(theta, Psi_nn, phi_n):
    beta = get_beta(theta)
    return (beta ** 2) * Psi_nn + beta * np.abs(phi_n) * np.cos(np.angle(phi_n) - theta)

def solve_p2_proposition1(Psi_nn, phi_n):
    arg_phi = np.angle(phi_n)
    theta_C = np.pi if arg_phi >= 0 else -np.pi
    theta_A = arg_phi
    theta_B = (arg_phi + theta_C) / 2.0

    f1, f2, f3 = [f_objective_element(t, Psi_nn, phi_n) for t in [theta_A, theta_B, theta_C]]
    denom = 4 * (f1 - 2 * f2 + f3)
    candidates = [theta_A, theta_B, theta_C]

    if np.abs(denom) > 1e-12:
        num = theta_C * (3 * f1 - 4 * f2 + f3) + theta_A * (f1 - 4 * f2 + 3 * f3)
        t_opt = np.clip(num / denom, min(theta_A, theta_C), max(theta_A, theta_C))
        candidates.append(t_opt)

    return candidates[np.argmax([f_objective_element(t, Psi_nn, phi_n) for t in candidates])]

def optimize_irs_ao(h_d, h_r, G, mode='prop1', max_iters=15, tol=1e-4):
    N = len(h_r)
    theta = np.random.choice([np.pi, -np.pi], size=N).astype(float)
    v = np.exp(1j * theta) if mode == 'ideal' else get_beta(theta) * np.exp(1j * theta)

    Phi_mat = np.diag(h_r.flatten().conj()) @ G
    Psi = Phi_mat @ Phi_mat.conj().T
    Ghd = Phi_mat @ h_d.flatten()

    prev_obj = 0
    for iteration in range(max_iters):
        for n in range(N):
            Psi_nn = float(Psi[n, n].real)
            sum_m = np.dot(Psi[n, :], v) - Psi[n, n] * v[n]
            phi_n = complex(2 * sum_m + 2 * Ghd[n])

            if mode == 'ideal':
                theta[n] = np.angle(phi_n)
                v[n] = np.exp(1j * theta[n])
            elif mode == 'prop1':
                theta[n] = solve_p2_proposition1(Psi_nn, phi_n)
                v[n] = get_beta(theta[n]) * np.exp(1j * theta[n])
            elif mode == '1d_search':
                arg_phi = np.angle(phi_n)
                theta_C = np.pi if arg_phi >= 0 else -np.pi
                t_grid = np.linspace(min(arg_phi, theta_C), max(arg_phi, theta_C), 50)
                theta[n] = t_grid[np.argmax([f_objective_element(t, Psi_nn, phi_n) for t in t_grid])]
                v[n] = get_beta(theta[n]) * np.exp(1j * theta[n])

        eff_channel = v.conj() @ Phi_mat + h_d.flatten().conj()
        current_obj = float(np.linalg.norm(eff_channel) ** 2)
        if np.abs(current_obj - prev_obj) < tol:
            break
        prev_obj = current_obj
    return theta

# ========================================================
# --- 5. KENH TRUYEN -------------------------------------
# ========================================================
def generate_channels(M, N, d_horizontal):
    d_AI = 500.0
    d_AU = np.sqrt(d_horizontal ** 2 + 2.0 ** 2)
    d_IU = np.sqrt((500.0 - d_horizontal) ** 2 + 2.0 ** 2)
    PL_0 = 10 ** (-40 / 10)
    G = np.sqrt(PL_0 * (d_AI ** -2.2)) * (np.random.randn(N, M) + 1j * np.random.randn(N, M)) / np.sqrt(2)
    h_r = np.sqrt(PL_0 * (d_IU ** -2.8)) * (np.random.randn(N, 1) + 1j * np.random.randn(N, 1)) / np.sqrt(2)
    h_d = np.sqrt(PL_0 * (d_AU ** -3.8)) * (np.random.randn(M, 1) + 1j * np.random.randn(M, 1)) / np.sqrt(2)
    return h_d, h_r, G

# ========================================================
# --- 6. DANH GIA 9 DUONG --------------------------------
# ========================================================
def evaluate_scenarios(h_d, h_r, G, P_T, sigma_squared):
    Phi_mat = np.diag(h_r.flatten().conj()) @ G
    hd_flat = h_d.flatten()

    # Base no IRS
    w_no_irs = np.sqrt(P_T) * hd_flat.conj() / np.linalg.norm(hd_flat)
    r_no_irs = np.log2(1 + np.abs(hd_flat @ w_no_irs) ** 2 / sigma_squared)

    # 1. Ideal IRS
    theta_ideal = optimize_irs_ao(h_d, h_r, G, mode='ideal')
    h_eff_1 = np.exp(1j * theta_ideal).conj() @ Phi_mat + hd_flat.conj()
    w_ideal = np.sqrt(P_T) * h_eff_1.conj() / np.linalg.norm(h_eff_1)
    r_ideal = np.log2(1 + np.abs(h_eff_1 @ w_ideal) ** 2 / sigma_squared)

    # Ideal Assumption
    v_prac_eval = get_beta(theta_ideal) * np.exp(1j * theta_ideal)
    h_eff_8 = v_prac_eval.conj() @ Phi_mat + hd_flat.conj()
    r_ideal_assump = np.log2(1 + np.abs(h_eff_8 @ w_ideal) ** 2 / sigma_squared)

    # AO Prop1 & 1D
    theta_p1 = optimize_irs_ao(h_d, h_r, G, mode='prop1')
    v_p1 = get_beta(theta_p1) * np.exp(1j * theta_p1)
    h_eff_6 = v_p1.conj() @ Phi_mat + hd_flat.conj()
    r_ao_prop1 = np.log2(1 + P_T * np.linalg.norm(h_eff_6) ** 2 / sigma_squared)

    theta_1d = optimize_irs_ao(h_d, h_r, G, mode='1d_search')
    v_1d = get_beta(theta_1d) * np.exp(1j * theta_1d)
    h_eff_7 = v_1d.conj() @ Phi_mat + hd_flat.conj()
    r_ao_1d = np.log2(1 + P_T * np.linalg.norm(h_eff_7) ** 2 / sigma_squared)

    # Kich hoat 4 kieu DE (Truyen chung 1 hat giong AO de cong bang)
    
    # 2. DE best1bin
    v_de_b1 = optimize_hardware_de(h_d, h_r, G, theta_seed=theta_p1, strategy='best1bin')
    h_eff_2 = v_de_b1.conj() @ Phi_mat + hd_flat.conj()
    r_de_b1 = np.log2(1 + P_T * np.linalg.norm(h_eff_2) ** 2 / sigma_squared)

    # 3. DE rand1bin
    v_de_r1 = optimize_hardware_de(h_d, h_r, G, theta_seed=theta_p1, strategy='rand1bin')
    h_eff_3 = v_de_r1.conj() @ Phi_mat + hd_flat.conj()
    r_de_r1 = np.log2(1 + P_T * np.linalg.norm(h_eff_3) ** 2 / sigma_squared)

    # 4. DE best2bin
    v_de_b2 = optimize_hardware_de(h_d, h_r, G, theta_seed=theta_p1, strategy='best2bin')
    h_eff_4 = v_de_b2.conj() @ Phi_mat + hd_flat.conj()
    r_de_b2 = np.log2(1 + P_T * np.linalg.norm(h_eff_4) ** 2 / sigma_squared)

    # 5. DE rand2bin
    v_de_r2 = optimize_hardware_de(h_d, h_r, G, theta_seed=theta_p1, strategy='rand2bin')
    h_eff_5 = v_de_r2.conj() @ Phi_mat + hd_flat.conj()
    r_de_r2 = np.log2(1 + P_T * np.linalg.norm(h_eff_5) ** 2 / sigma_squared)

    # Thu tu return: 
    # 1:Ideal, 2:best1bin, 3:rand1bin, 4:best2bin, 5:rand2bin, 6:AO-Prop1, 7:AO-1D, 8:IdealAssump, 9:NoIRS
    return r_ideal, r_de_b1, r_de_r1, r_de_b2, r_de_r2, r_ao_prop1, r_ao_1d, r_ideal_assump, r_no_irs

# ========================================================
# --- 7. VONG LAP CHINH ----------------------------------
# ========================================================
def run_sweep(sweep_name, x_values, N_of, d_of, P_T, sigma_squared):
    res = {i: [] for i in range(1, 10)}  # Dictionary 9 key cho 9 duong

    for x in x_values:
        N, d = N_of(x), d_of(x)
        ckpt_path = os.path.join(CHECKPOINT_DIR, f"{sweep_name}_x{x}_9curves.npz")

        if os.path.exists(ckpt_path):
            avg = np.load(ckpt_path)["avg"]
            print(f"[{sweep_name}] x={x}: da load checkpoint.")
        else:
            t0 = time.time()
            rates = []
            for k in range(REALIZATIONS):
                h_d, h_r, G = generate_channels(2, N, d)
                rates.append(evaluate_scenarios(h_d, h_r, G, P_T, sigma_squared))
                if (k + 1) % max(1, REALIZATIONS // 5) == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / (k + 1) * (REALIZATIONS - k - 1)
                    print(f"    [{sweep_name}] x={x}: {k+1}/{REALIZATIONS} "
                          f"(elapsed {elapsed:.0f}s, ETA {eta:.0f}s)")
            avg = np.mean(rates, axis=0)
            np.savez(ckpt_path, avg=avg)
            print(f"[{sweep_name}] Xong x={x} | {time.time()-t0:.1f}s | "
                  f"DE(best2bin)={avg[3]:.3f} vs AO={avg[5]:.3f}")

        for i in range(9):
            res[i + 1].append(avg[i])

    return res

# ========================================================
# --- 8. VE DO THI 9 DUONG--------------------------------
# ========================================================
def draw_plots(ax, x_data, data_dict, title, xlabel):
    ax.plot(x_data, data_dict[1], 'r--', linewidth=2, label='1) Upper Bound: Ideal IRS')
    
    # 4 Duong DE
    ax.plot(x_data, data_dict[2], marker='D', color='magenta', linestyle='-', linewidth=2.5, markersize=7, label='2) Opt HW (DE: best1bin)')
    ax.plot(x_data, data_dict[3], marker='s', color='cyan', linestyle='-.', linewidth=2, markersize=6, label='3) Opt HW (DE: rand1bin)')
    ax.plot(x_data, data_dict[4], marker='^', color='purple', linestyle='-', linewidth=2.5, markersize=7, label='4) Opt HW (DE: best2bin)')
    ax.plot(x_data, data_dict[5], marker='v', color='brown', linestyle='-.', linewidth=2, markersize=6, label='5) Opt HW (DE: rand2bin)')
    
    # 2 Duong AO
    ax.plot(x_data, data_dict[6], 'g-', linewidth=2, label='6) Fixed HW Phase Opt (AO: Prop 1)')
    ax.plot(x_data, data_dict[7], 'b--', dashes=(5, 5), linewidth=1.5, label='7) Fixed HW Phase Opt (AO: 1D Search)')
    
    # Baselines
    ax.plot(x_data, data_dict[8], color='orange', linestyle=':', linewidth=2.5, label='8) Practical IRS with Ideal Assumption')
    ax.plot(x_data, data_dict[9], 'k--*', markersize=9, label='9) Lower Bound: No IRS')

    ax.set_title(title, fontweight='bold', fontsize=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel('Achievable Rate (bits/s/Hz)', fontsize=11)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, linestyle='--', alpha=0.7)

# ========================================================
# --- 9. MAIN --------------------------------------------
# ========================================================
if __name__ == "__main__":
    print("=" * 70)
    print(f"REALIZATIONS = {REALIZATIONS} | 4 CHIEN LUOC DE DONG THOI")
    print("=" * 70)

    P_T = 10 ** ((36 - 30) / 10)
    sigma_squared = 10 ** ((-94 - 30) / 10)

    distances = [480, 485, 490, 495, 500]
    elements = [10, 20, 30, 40, 50]

    t_start = time.time()

    res_fig1 = run_sweep("fig1", distances, N_of=lambda d: 40, d_of=lambda d: d,
                          P_T=P_T, sigma_squared=sigma_squared)
    res_fig2 = run_sweep("fig2", elements, N_of=lambda n: n, d_of=lambda n: 498.0,
                          P_T=P_T, sigma_squared=sigma_squared)

    print(f"\nTONG THOI GIAN CHAY: {(time.time()-t_start)/3600:.2f} gio")

    np.savez(OUT_NPZ, distances=distances, elements=elements,
             **{f"fig1_{k}": v for k, v in res_fig1.items()},
             **{f"fig2_{k}": v for k, v in res_fig2.items()})

    plt.figure(figsize=(16, 7.5))
    ax1 = plt.subplot(1, 2, 1)
    draw_plots(ax1, distances, res_fig1, 'Fig 1: Rate vs Distance (N=40)', 'Distance d (m)')
    
    ax2 = plt.subplot(1, 2, 2)
    draw_plots(ax2, elements, res_fig2, 'Fig 2: Rate vs Number of elements (d=498m)', 'Number of reflecting elements: N')
    
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=300)
    print(f"Da luu hinh vao {OUT_PNG} va so lieu vao {OUT_NPZ}")
    plt.show()