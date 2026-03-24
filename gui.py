import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox

# Ensure AIproject.py is in the same directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from AIproject import Package, Vehicle, genetic_algorithm, simulated_annealing, cost, euclidean

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Delivery Optimizer")
        self.geometry("700x600")
        self.packages = []

        # --- Load CSV ---
        tk.Button(self, text="Load packages CSV", command=self.load_csv).pack(pady=10)

        # --- Vehicles setup ---
        vc_frame = tk.Frame(self); vc_frame.pack(pady=5)
        tk.Label(vc_frame, text="Number of vehicles:").grid(row=0, column=0)
        self.num_var = tk.IntVar(value=2)
        tk.Spinbox(vc_frame, from_=1, to=10, textvariable=self.num_var,
                   width=5, command=self.update_capacities).grid(row=0, column=1, padx=5)

        self.cap_frame = tk.Frame(self); self.cap_frame.pack(pady=5)
        self.cap_entries = []
        self.update_capacities()

        # --- Run buttons ---
        btn_frame = tk.Frame(self); btn_frame.pack(pady=10)
        tk.Button(btn_frame, text="Run GA",  width=12, command=self.run_ga).grid(row=0, column=0, padx=5)
        tk.Button(btn_frame, text="Run SA",  width=12, command=self.run_sa).grid(row=0, column=1, padx=5)
        tk.Button(btn_frame, text="Compare", width=12, command=self.run_compare).grid(row=0, column=2, padx=5)
        tk.Button(btn_frame, text="Export",  width=12, command=self.export_results).grid(row=0, column=3, padx=5)

        # --- Parameters ---
        param_frame = tk.Frame(self); param_frame.pack(pady=5)
        # GA
        tk.Label(param_frame, text="GA pop size:").grid(row=0, column=0, sticky="e")
        self.ga_pop_var = tk.IntVar(value=100)
        tk.Entry(param_frame, textvariable=self.ga_pop_var, width=5).grid(row=0, column=1, padx=5)
        tk.Label(param_frame, text="GA mut rate:").grid(row=0, column=2, sticky="e")
        self.ga_mut_var = tk.DoubleVar(value=0.02)
        tk.Entry(param_frame, textvariable=self.ga_mut_var, width=5).grid(row=0, column=3, padx=5)
        tk.Label(param_frame, text="GA gens:").grid(row=0, column=4, sticky="e")
        self.ga_gen_var = tk.IntVar(value=200)
        tk.Entry(param_frame, textvariable=self.ga_gen_var, width=5).grid(row=0, column=5, padx=5)
        # SA
        tk.Label(param_frame, text="SA init temp:").grid(row=1, column=0, sticky="e")
        self.sa_temp_var = tk.DoubleVar(value=1000.0)
        tk.Entry(param_frame, textvariable=self.sa_temp_var, width=5).grid(row=1, column=1, padx=5)
        tk.Label(param_frame, text="SA cool rate:").grid(row=1, column=2, sticky="e")
        self.sa_cr_var = tk.DoubleVar(value=0.95)
        tk.Entry(param_frame, textvariable=self.sa_cr_var, width=5).grid(row=1, column=3, padx=5)
        tk.Label(param_frame, text="SA iter:").grid(row=1, column=4, sticky="e")
        self.sa_it_var = tk.IntVar(value=100)
        tk.Entry(param_frame, textvariable=self.sa_it_var, width=5).grid(row=1, column=5, padx=5)

        # --- Results labels ---
        self.result_frame = tk.Frame(self); self.result_frame.pack(pady=5)
        tk.Label(self.result_frame, text="GA cost:").grid(row=0, column=0, sticky="e")
        self.ga_cost_lbl = tk.Label(self.result_frame, text="N/A"); self.ga_cost_lbl.grid(row=0, column=1, padx=5)
        tk.Label(self.result_frame, text="GA time (s):").grid(row=0, column=2, sticky="e")
        self.ga_time_lbl = tk.Label(self.result_frame, text="N/A"); self.ga_time_lbl.grid(row=0, column=3, padx=5)
        tk.Label(self.result_frame, text="SA cost:").grid(row=1, column=0, sticky="e")
        self.sa_cost_lbl = tk.Label(self.result_frame, text="N/A"); self.sa_cost_lbl.grid(row=1, column=1, padx=5)
        tk.Label(self.result_frame, text="SA time (s):").grid(row=1, column=2, sticky="e")
        self.sa_time_lbl = tk.Label(self.result_frame, text="N/A"); self.sa_time_lbl.grid(row=1, column=3, padx=5)

        # --- Text log for paths ---
        self.log = tk.Text(self, wrap="word", height=15)
        self.log.pack(fill="both", padx=10, pady=(10,0))

    def load_csv(self):
        path = filedialog.askopenfilename(title="Select CSV", filetypes=[("CSV files","*.csv")])
        if not path: return
        self.packages.clear()
        try:
            with open(path) as f:
                for line in f:
                    x,y,w,p = line.strip().split(',')
                    self.packages.append(Package(float(x),float(y),float(w),int(p)))
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load CSV:\n{e}")
            return
        messagebox.showinfo("Loaded", f"{len(self.packages)} packages loaded.")

    def update_capacities(self):
        for w in self.cap_frame.winfo_children(): w.destroy()
        self.cap_entries.clear()
        for i in range(self.num_var.get()):
            tk.Label(self.cap_frame, text=f"Capacity of vehicle {i+1}:")\
              .grid(row=i, column=0, sticky="w", padx=5)
            e = tk.Entry(self.cap_frame, width=10); e.insert(0,"100")
            e.grid(row=i, column=1, padx=5, pady=2)
            self.cap_entries.append(e)

    def build_vehicles(self):
        vs = []
        try:
            for e in self.cap_entries:
                vs.append(Vehicle(float(e.get())))
        except ValueError:
            messagebox.showerror("Error","Invalid capacity value.")
        return vs

    def show_route_log(self, sol):
        self.log.delete("1.0", tk.END)
        depot = Package(0,0,0,0)
        for vid, v in enumerate(sol, start=1):
            self.log.insert(tk.END, f"🚚 Truck {vid} path:\n")
            prev, total = depot, 0.0
            for pkg in v.route:
                d = euclidean(prev, pkg)
                src = "Depot" if prev is depot else f"({prev.x},{prev.y})"
                dst = f"({pkg.x},{pkg.y})"
                self.log.insert(tk.END, f"  From {src} to {dst}: {d:.2f} Km\n")
                total += d; prev = pkg
            # Return to depot
            d = euclidean(prev, depot)
            self.log.insert(tk.END, f"  From ({prev.x},{prev.y}) to Depot: {d:.2f} Km\n")
            total += d
            self.log.insert(tk.END, f"Total distance for Truck {vid}: {total:.2f} Km\n\n")

    def run_ga(self):
        if not self.packages:
            return messagebox.showwarning("Warning","Load CSV first.")
        vehicles = self.build_vehicles()
        maxc = max(v.capacity for v in vehicles)
        for pkg in self.packages:
            if pkg.weight > maxc:
                return messagebox.showerror("Error",
                    f"Package weight {pkg.weight} exceeds max={maxc}.")
        pop, mrate, gens = self.ga_pop_var.get(), self.ga_mut_var.get(), self.ga_gen_var.get()
        t0 = time.perf_counter()
        sol = genetic_algorithm(self.packages, vehicles,
                                population_size=pop,
                                mutation_rate=mrate,
                                generations=gens)
        t1 = time.perf_counter()
        self.show_route_log(sol)
        self.ga_cost_lbl.config(text=f"{cost(sol, len(self.packages)):.2f}")
        self.ga_time_lbl.config(text=f"{t1-t0:.3f}")
        self.last_solution = sol

    def run_sa(self):
        if not self.packages:
            return messagebox.showwarning("Warning","Load CSV first.")
        vehicles = self.build_vehicles()
        maxc = max(v.capacity for v in vehicles)
        for pkg in self.packages:
            if pkg.weight > maxc:
                return messagebox.showerror("Error",
                    f"Package weight {pkg.weight} exceeds max={maxc}.")
        iters, T0, cr = self.sa_it_var.get(), self.sa_temp_var.get(), self.sa_cr_var.get()
        t0 = time.perf_counter()
        sol = simulated_annealing(self.packages, vehicles,
                                  initial_temp=T0,
                                  cooling_rate=cr,
                                  iterations=iters)
        t1 = time.perf_counter()
        self.show_route_log(sol)
        self.sa_cost_lbl.config(text=f"{cost(sol, len(self.packages)):.2f}")
        self.sa_time_lbl.config(text=f"{t1-t0:.3f}")
        self.last_solution = sol

    def run_compare(self):
        if not self.packages:
            return messagebox.showwarning("Warning","Load CSV first.")
        vehicles = self.build_vehicles()
        maxc = max(v.capacity for v in vehicles)
        for pkg in self.packages:
            if pkg.weight > maxc:
                return messagebox.showerror("Error",
                    f"Package weight {pkg.weight} exceeds max={maxc}.")
        # GA
        pop, mrate, gens = self.ga_pop_var.get(), self.ga_mut_var.get(), self.ga_gen_var.get()
        t0 = time.perf_counter()
        ga_sol = genetic_algorithm(self.packages, vehicles,
                                   population_size=pop,
                                   mutation_rate=mrate,
                                   generations=gens)
        t1 = time.perf_counter()
        # SA
        iters, T0, cr = self.sa_it_var.get(), self.sa_temp_var.get(), self.sa_cr_var.get()
        t2 = time.perf_counter()
        sa_sol = simulated_annealing(self.packages, vehicles,
                                     initial_temp=T0,
                                     cooling_rate=cr,
                                     iterations=iters)
        t3 = time.perf_counter()
        # Display SA route
        self.show_route_log(sa_sol)
        # Update result labels
        self.ga_cost_lbl.config(text=f"{cost(ga_sol, len(self.packages)):.2f}")
        self.ga_time_lbl.config(text=f"{t1-t0:.3f}")
        self.sa_cost_lbl.config(text=f"{cost(sa_sol, len(self.packages)):.2f}")
        self.sa_time_lbl.config(text=f"{t3-t2:.3f}")
        self.last_solution = sa_sol

    def export_results(self):
        if not hasattr(self, 'last_solution'):
            return messagebox.showwarning("Warning","No solution to export.")
        # CSV
        csv_path = filedialog.asksaveasfilename(defaultextension=".csv",
                                                filetypes=[("CSV files","*.csv")],
                                                title="Save routes as CSV")
        if csv_path:
            try:
                with open(csv_path,'w') as f:
                    f.write("vehicle,x,y,weight,priority\n")
                    for vid, v in enumerate(self.last_solution, start=1):
                        for pkg in v.route:
                            f.write(f"{vid},{pkg.x},{pkg.y},{pkg.weight},{pkg.priority}\n")
            except Exception as e:
                return messagebox.showerror("Error",f"Failed to save CSV:\n{e}")
        messagebox.showinfo("Exported","Routes exported successfully.")

if __name__ == '__main__':
    App().mainloop()