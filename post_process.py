import pandas as pd
import glob
import os
import matplotlib.pyplot as plt
import numpy as np
import argparse
from sklearn.linear_model import LinearRegression


def consolidate_results(path):

    # Find all matching CSV files
    csv_files = glob.glob(os.path.join(path, "*.csv"))

    # List to store individual DataFrames
    dataframes = []

    # Iterate over each file
    for file in csv_files:
        try:
            df = pd.read_csv(file)

            # Append only if the DataFrame is not empty
            if not df.empty:
                dataframes.append(df)

        except Exception as e:
            print(f"Error processing {file}: {e}")

    final_df = pd.concat(dataframes, ignore_index=True)

    final_df["error_by_n"] = final_df["error"] / final_df["n_nodes"] ** 0.5
    # Group by Algorithm and sigma, then compute mean and std for frac_of_matched_vertices
    summary_df = final_df.groupby(["Algorithm", "sigma", "n_nodes"])[["frac_of_matched_vertices", "error_by_n"]].agg(["mean"]).reset_index()
    # flatten column names
    summary_df.columns = ["_".join(col).strip("_") if isinstance(col, tuple) else col for col in summary_df.columns.values]
    summary_df.to_csv(os.path.join(path, "combined_data.csv"), index=False)
    return summary_df

class Plotter:
    # global style settings
    title_size = 20
    label_size = 18
    tick_size = 15
    list_marker = ["o", "s", "v", ".", "p"]
    list_color = ["#648FFF", "#DC267F", "#785EF0", "#FE6100", "#FFB000"]
    linewidth = 3
    markersize = 9
    list_linestyle = ["solid", "dashed", "dashdot", "dotted", (5, (10, 3))]
    
    def __init__(self, summary_df, path):
        self.summary_df = summary_df
        self.path = path

    def plot_comparing_algos(self):
        # Comparing the three algos for n = 400
        label = ["Birkhoff", "Simplex", "GRAMPA"]
        count = 0
        for algo in [1, 2, 4]:
            algo_df = self.summary_df[(summary_df["Algorithm"] == algo) & (summary_df["n_nodes"] == 400)]

            plt.plot(
                algo_df["sigma"],
                algo_df["frac_of_matched_vertices_mean"],
                label=label[count],
                color=self.list_color[count],
                marker=self.list_marker[count],
                markersize=self.markersize,
                linewidth=self.linewidth,
                linestyle=self.list_linestyle[count]
            )
            count += 1

        plt.xlabel(r"Sigma $(\sigma)$", fontsize=self.label_size)
        plt.ylabel("Fraction of Matched Vertices", fontsize=self.label_size)
        plt.xticks(fontsize=self.tick_size)
        plt.yticks(fontsize=self.tick_size)
        plt.title(r"$n = 400$", fontsize=self.title_size)
        plt.legend(fontsize=16)
        # plt.grid(True)
        plt.savefig(os.path.join(path, "algos.eps"), bbox_inches='tight')
        plt.savefig(os.path.join(path, "algos.png"), bbox_inches='tight')
        plt.clf()

    def plot_error_vs_n(self):
        birkhoff_df = self.summary_df[(self.summary_df["Algorithm"] == 1) & (self.summary_df["n_nodes"] == 400)]

        fig, ax1 = plt.subplots()

        # Primary y-axis (Temperature)
        ax1.set_xlabel(r"Sigma $(\sigma)$", fontsize=self.label_size)
        ax1.set_ylabel("Fraction of Matched Vertices", fontsize=self.label_size)
        ax1.plot(birkhoff_df["sigma"], birkhoff_df["frac_of_matched_vertices_mean"],
                color=self.list_color[0],
                marker=self.list_marker[0],
                markersize=self.markersize,
                linewidth=self.linewidth,
                linestyle=self.list_linestyle[0])

        # Secondary y-axis (Humidity)
        ax2 = ax1.twinx()
        ax2.set_ylabel(r"$\|X^\star-\Pi^\star\| / \sqrt{n}$", fontsize=self.label_size)
        ax2.plot(birkhoff_df["sigma"], birkhoff_df["error_by_n_mean"], 
                color=self.list_color[1],
                marker=self.list_marker[1],
                markersize=self.markersize,
                linewidth=self.linewidth,
                linestyle=self.list_linestyle[1])
        ax2.tick_params(axis="y", labelsize=self.tick_size, colors=self.list_color[1])
        ax1.tick_params(axis="y", labelsize=self.tick_size, colors=self.list_color[0])
        ax1.tick_params(axis="x", labelsize=self.tick_size)
        plt.title(r"Birkhoff Relaxation with $n = 400$", fontsize=self.title_size)

        plt.savefig(os.path.join(path, "error.eps"), bbox_inches='tight')
        plt.savefig(os.path.join(path, "error.png"), bbox_inches='tight')
        plt.clf()

    def plot_birkhoff_vs_n(self):
        # Function of n for Birkhoff Relaxation
        count = 0
        for n_nodes in [100, 200, 300, 400, 500]:
            birkhoff_n_df = self.summary_df[(self.summary_df["Algorithm"] == 1) & (self.summary_df["n_nodes"] == n_nodes)]
            plt.plot(
                birkhoff_n_df["sigma"],
                birkhoff_n_df["frac_of_matched_vertices_mean"],
                label=f"n = {n_nodes}",
                color=self.list_color[count],
                marker=self.list_marker[count],
                markersize=9,
                linewidth=3,
                linestyle=self.list_linestyle[count]
            )
            count += 1

        plt.xlabel(r"Sigma $(\sigma)$", fontsize=self.label_size)
        plt.ylabel("Fraction of Matched Vertices", fontsize=self.label_size)
        plt.xticks(fontsize=self.tick_size)
        plt.yticks(fontsize=self.tick_size)
        plt.title(f"Birkhoff Relaxation", fontsize=self.title_size)
        plt.legend(fontsize=self.label_size)
        # plt.grid(True)
        plt.savefig(os.path.join(path, "birkhoff.eps"), bbox_inches='tight')
        plt.savefig(os.path.join(path, "birkhoff.png"), bbox_inches='tight')
        plt.clf()

    def plot_sigma_vs_n(self):
        # \sigma corresponding to error_by_n_mean = 0.5
        filtered_df = self.summary_df[self.summary_df["Algorithm"] == 1]

        filtered_df = filtered_df[(filtered_df["error_by_n_mean"] >= 0.35) & (filtered_df["error_by_n_mean"] <= 0.65)]

        # for each n_nodes, regress scaled_error ~ sigma and solve for scaled_error=0.5
        sigma_05_list = []
        for n, group in filtered_df.groupby('n_nodes'):
            X = group[['sigma']].values.reshape(-1,1)
            y = group['error_by_n_mean'].values
            
            if len(np.unique(X)) < 2:
                continue  # not enough points
            
            model = LinearRegression().fit(X,y)
            a = model.coef_[0]
            b = model.intercept_
            # solve a*sigma + b = 0.5
            sigma_05 = (0.5 - b)/a if a != 0 else np.nan
            
            sigma_05_list.append((n, sigma_05))

            # collect into DataFrame
            df_sigma05 = pd.DataFrame(sigma_05_list, columns=['n_nodes','sigma_0.5'])

            # --- log-log regression and plot ---
            # drop invalid rows
            df_plot = df_sigma05.dropna()
            df_plot = df_plot[(df_plot['n_nodes'] > 0) & (df_plot['sigma_0.5'] > 0)].copy()

            # log transform
            df_plot['log_n'] = np.log(df_plot['n_nodes'])
            df_plot['log_sigma05'] = np.log(df_plot['sigma_0.5'])

            # linear regression on logs
            X = df_plot[['log_n']].values
            y = df_plot['log_sigma05'].values
            model = LinearRegression().fit(X, y)
            slope = model.coef_[0]
            intercept = model.intercept_

            # fitted line
            x_line = np.linspace(df_plot['log_n'].min(), df_plot['log_n'].max(), 100)
            y_line = model.predict(x_line.reshape(-1,1))

            plt.figure()
            plt.scatter(df_plot['log_n'], df_plot['log_sigma05'], label='simulated', color="#648FFF", s=80)
            plt.plot(x_line, y_line, color="#DC267F", label='fit', linewidth=self.linewidth)
            plt.xticks(fontsize=self.tick_size)
            plt.yticks(fontsize=self.tick_size)
            plt.xlabel(r"$\log n$", fontsize=self.label_size)
            plt.ylabel(r"$\log \sigma: \frac{\|AX-XB\|_F}{\sqrt{n}} = 0.5$", fontsize=self.label_size)
            plt.legend(fontsize=self.label_size)
            plt.title(rf"Fit: $\sigma \sim n^{{{slope:.3f}}}$", fontsize=self.title_size)
            plot_png = os.path.join(path, "sqrt_n_threshold.png")
            plot_eps = os.path.join(path, "sqrt_n_threshold.eps")
            plt.savefig(plot_png, bbox_inches='tight')
            plt.savefig(plot_eps, bbox_inches='tight')
            plt.clf()

if __name__ == "__main__":
    path = os.path.join(os.getcwd(), "sim_results")
    summary_df = consolidate_results(path)
    plots = Plotter(summary_df=summary_df, path=path)

    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", choices=["comparing_algos", "birkhoff_vs_n", "error_vs_n", "sigma_vs_n"], 
                        required=True, help="Which plot to generate")
    args = parser.parse_args()
    function_to_run = f"plot_{args.plot}"
    getattr(plots, function_to_run)()
