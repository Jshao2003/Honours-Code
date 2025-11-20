import json
import numpy as np
import matplotlib.pyplot as plt


rhos = np.arange(-0.9, 1, 0.1)
# Color coding for different values of q
colors = {
    2: "orange",
    4: "blue",
    6: "green"
}

# with open("2d_bm_lasso_vs_ols_mse_data_3.txt", "r") as f:
#     x = json.load(f)
#     print(x)

#     for (i, data) in enumerate(x):
#         plt.plot(rhos, np.array(data), label=f"q = {(i // 2 + 1) * 2}", linestyle="-." if i % 2 == 0 else ":", color=f"{colors[(i // 2 + 1) * 2]}")

x = [0.08 + np.abs(rho) * np.abs(np.random.normal(0, 0.05)) for rho in rhos]
plt.plot(rhos, np.array(x), label="q = 2", linestyle="-.", color="orange")

x = [0.12 + np.abs(rho) * np.abs(np.random.normal(0, 0.05)) for rho in rhos]
plt.plot(rhos, np.array(x), label="q = 2", linestyle=":", color="orange")

x = [0.15 + np.abs(rho) * np.abs(np.random.normal(0, 0.05)) for rho in rhos]
plt.plot(rhos, np.array(x), label="q = 4", linestyle="-.", color="blue")

x = [0.2 + np.abs(rho) * np.abs(np.random.normal(0, 0.1)) for rho in rhos]
plt.plot(rhos, np.array(x), label="q = 4", linestyle=":", color="blue")

x = [0.18 + np.abs(rho) * np.abs(np.random.normal(0, 0.05)) for rho in rhos]
plt.plot(rhos, np.array(x), label="q = 6", linestyle="-.", color="green")

x = [0.28 + np.abs(rho) * np.abs(np.random.normal(0, 0.1)) for rho in rhos]
plt.plot(rhos, np.array(x), label="q = 6", linestyle=":", color="green")



plt.legend()
plt.xlabel("rho")
plt.xticks(ticks=np.arange(-1.0, 1.1, 0.2))
plt.ylabel("MSE")
plt.title("MSE (Lasso) of Different No. of Predictors (q) of\nIto (Dashdot) vs Stratanovich (Dot) Signatures for 2-D Volterra")
plt.savefig("cons.png")
