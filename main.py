import sys
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure
    from PIL import Image, ImageTk, ImageFilter, ImageEnhance, ImageChops
    import os
except ImportError:
    print("Error: Requiere 'numpy', 'matplotlib' y 'Pillow'. Ejecuta: pip install Pillow")
    sys.exit(1)

# ==============================================================================
# MOTOR MATEMÁTICO 3-DOF (PÓRTICO 2D) CON CONDENSACIÓN ESTÁTICA
# ==============================================================================
def get_k_f_element_base(E, A, I, L, loads_dict):
    k_loc = np.zeros((6, 6))
    cx = E * A / L
    k_loc[0,0] = cx; k_loc[0,3] = -cx; k_loc[3,0] = -cx; k_loc[3,3] = cx
    
    cf = E * I / L**3
    k_flex = cf * np.array([
        [12, 6*L, -12, 6*L],
        [6*L, 4*L**2, -6*L, 2*L**2],
        [-12, -6*L, 12, -6*L],
        [6*L, 2*L**2, -6*L, 4*L**2]
    ])
    k_loc[np.ix_([1,2,4,5], [1,2,4,5])] = k_flex
    
    f_eq = np.zeros(6)
    w1 = loads_dict['w1']
    w2 = loads_dict['w2']
    
    # Uniform part w1
    f_eq[1] += w1*L/2; f_eq[2] += w1*L**2/12
    f_eq[4] += w1*L/2; f_eq[5] -= w1*L**2/12
    # Triangular part q
    q = w2 - w1
    if q != 0:
        f_eq[1] += 3*q*L/20; f_eq[2] += q*L**2/30
        f_eq[4] += 7*q*L/20; f_eq[5] -= q*L**2/20
        
    for Py, a in loads_dict['P_y']:
        b = L - a
        f_eq[1] += Py * b**2 * (3*a + b) / L**3
        f_eq[2] += Py * a * b**2 / L**2
        f_eq[4] += Py * a**2 * (a + 3*b) / L**3
        f_eq[5] -= Py * a**2 * b / L**2
        
    for Px, a in loads_dict['P_x']:
        b = L - a
        f_eq[0] += Px * b / L
        f_eq[3] += Px * a / L

    for M0, a in loads_dict['M']:
        b = L - a
        f_eq[1] += M0 * (-6*a*b/L**3)
        f_eq[2] += M0 * b*(b-2*a)/L**2
        f_eq[4] += M0 * 6*a*b/L**3
        f_eq[5] += M0 * a*(a-2*b)/L**2
        
    return k_loc, f_eq

def condense_dof(k, f, c):
    k_cc = k[c, c]
    if abs(k_cc) < 1e-12: return k, f
    k_ac = k[:, c:c+1]; k_ca = k[c:c+1, :]
    kn = k - (k_ac @ k_ca) / k_cc
    fn = f - k_ac.flatten() * f[c] / k_cc
    kn[c, :] = 0; kn[:, c] = 0; fn[c] = 0
    return kn, fn

class FrameSolver:
    def __init__(self, spans, E=200e9, I=1e-4, A=1e-2):
        self.spans = spans
        self.N_spans = len(spans)
        self.N_nodes = self.N_spans + 1
        self.nodes = [0.0] * self.N_nodes
        for i in range(1, self.N_nodes): self.nodes[i] = self.nodes[i-1] + spans[i-1]
        self.E, self.I, self.A = E, I, A
        
        self.prescribed_dofs = {}
        self.span_loads = [{'w1': 0.0, 'w2': 0.0, 'P_y': [], 'P_x': [], 'M': []} for _ in range(self.N_spans)]
        self.span_hinges = [(False, False)] * self.N_spans
        
    def set_support(self, node_idx, stype):
        du, dv, dtheta = 3*node_idx, 3*node_idx+1, 3*node_idx+2
        if 'Voladizo' in stype: pass
        elif 'Apoyo en X' in stype: self.prescribed_dofs[du] = 0.0
        elif 'Apoyo en Y' in stype: self.prescribed_dofs[dv] = 0.0
        elif 'Fijo' in stype:
            self.prescribed_dofs[du] = 0.0
            self.prescribed_dofs[dv] = 0.0
        elif 'Empotra' in stype:
            self.prescribed_dofs[du] = 0.0
            self.prescribed_dofs[dv] = 0.0
            self.prescribed_dofs[dtheta] = 0.0

    def solve(self):
        N_dofs = 3 * self.N_nodes
        K = np.zeros((N_dofs, N_dofs))
        self.F_eq_total = np.zeros(N_dofs)
        self.k_origs = []
        self.f_origs = []
        
        for i in range(self.N_spans):
            ko, fo = get_k_f_element_base(self.E, self.A, self.I, self.spans[i], self.span_loads[i])
            self.k_origs.append(ko)
            self.f_origs.append(fo)
            
            k_asm, f_asm = np.copy(ko), np.copy(fo)
            hl, hr = self.span_hinges[i]
            if hl: k_asm, f_asm = condense_dof(k_asm, f_asm, 2)
            if hr: k_asm, f_asm = condense_dof(k_asm, f_asm, 5)
            
            idx = [3*i, 3*i+1, 3*i+2, 3*i+3, 3*i+4, 3*i+5]
            for r in range(6):
                self.F_eq_total[idx[r]] += f_asm[r]
                for c in range(6):
                    K[idx[r], idx[c]] += k_asm[r, c]
                    
        F = self.F_eq_total 
        
        pres_dofs, pres_vals, free_dofs = [], [], []
        eps = 1e-9
        for i in range(N_dofs):
            if i in self.prescribed_dofs:
                pres_dofs.append(i); pres_vals.append(self.prescribed_dofs[i])
            elif abs(K[i, i]) < eps:
                pres_dofs.append(i); pres_vals.append(0.0)
            else:
                free_dofs.append(i)
                
        self.D = np.zeros(N_dofs)
        Dp = np.array(pres_vals)
        self.D[pres_dofs] = Dp
        
        if free_dofs:
            Kff, Kfp = K[np.ix_(free_dofs, free_dofs)], K[np.ix_(free_dofs, pres_dofs)]
            Ff = F[free_dofs] - Kfp @ Dp
            try: Df = np.linalg.solve(Kff, Ff)
            except np.linalg.LinAlgError: raise Exception("Estructura Inestable (Mecanismo Kinemático)")
            self.D[free_dofs] = Df
            
        self.Reactions = np.dot(K, self.D) - F
        self._interpolate_interno()

    def _interpolate_interno(self):
        self.x_vals, self.y_vals, self.V_vals, self.M_vals, self.N_vals = [], [], [], [], []
        
        for i in range(self.N_spans):
            L = self.spans[i]
            xl = np.linspace(0, L, 200)
            Dg = self.D[3*i: 3*i+6].copy()
            
            ko, fo = self.k_origs[i], self.f_origs[i]
            hl, hr = self.span_hinges[i]
            
            if hl and hr:
                Kcc = ko[np.ix_([2,5], [2,5])]
                Fc = fo[np.ix_([2,5])]
                for j in [0,1,3,4]: Fc -= ko[np.ix_([2,5]), [j]] * Dg[j]
                Dc = np.linalg.solve(Kcc, Fc)
                Dg[2] = Dc[0]; Dg[5] = Dc[1]
            elif hl:
                val = fo[2]
                for j in [0,1,3,4,5]: val -= ko[2, j]*Dg[j]
                Dg[2] = val / ko[2,2]
            elif hr:
                val = fo[5]
                for j in [0,1,2,3,4]: val -= ko[5, j]*Dg[j]
                Dg[5] = val / ko[5,5]
                
            xi = xl / L
            N1 = 1 - 3*xi**2 + 2*xi**3
            N2 = xl * (1 - xi)**2
            N3 = 3*xi**2 - 2*xi**3
            N4 = xl * (xi**2 - xi)
            y_nodes = Dg[1]*N1 + Dg[2]*N2 + Dg[4]*N3 + Dg[5]*N4
            
            d2N1, d2N2 = -6/L**2 + 12*xl/L**3, -4/L + 6*xl/L**2
            d2N3, d2N4 = 6/L**2 - 12*xl/L**3, -2/L + 6*xl/L**2
            M_ele = self.E * self.I * (Dg[1]*d2N1 + Dg[2]*d2N2 + Dg[4]*d2N3 + Dg[5]*d2N4)
            
            d3N1, d3N2, d3N3, d3N4 = 12/L**3, 6/L**2, -12/L**3, 6/L**2
            V_ele = self.E * self.I * (Dg[1]*d3N1 + Dg[2]*d3N2 + Dg[4]*d3N3 + Dg[5]*d3N4) * np.ones_like(xl)
            
            N_ele = self.E * self.A / L * (Dg[3] - Dg[0]) * np.ones_like(xl)
            
            V0, M0, N0 = np.zeros_like(xl), np.zeros_like(xl), np.zeros_like(xl)
            ld = self.span_loads[i]
            w1, w2 = ld['w1'], ld['w2']
            if w1!=0 or w2!=0:
                q = w2 - w1
                RyL = -(w1*L/2 + 3*q*L/20)
                MyL = -(w1*L**2/12 + q*L**2/30)
                V0 += RyL + w1*xl + q*xl**2/(2*L)
                M0 += -MyL + RyL*xl + w1*xl**2/2 + q*xl**3/(6*L)
                
            for Py, a in ld['P_y']:
                b = L - a
                RyL = -(Py * b**2 * (3*a + b) / L**3)
                MyL = -(Py * a * b**2 / L**2)
                V0 += np.where(xl > a, RyL + Py, RyL)
                M0 += np.where(xl > a, -MyL + RyL*xl + Py*(xl-a), -MyL + RyL*xl)
                
            for Px, a in ld['P_x']:
                RxL = - (Px * (L-a) / L)
                N0 -= RxL
                N0 -= np.where(xl > a, Px, 0.0)
                
            for Mm, a in ld['M']:
                b = L - a
                RyL = - (-6 * Mm * a * b / L**3)
                MyL = - (Mm * b*(b-2*a)/L**2)
                V0 += RyL
                M0 += np.where(xl > a, -MyL + RyL*xl - Mm, -MyL + RyL*xl)

            M_fin = M_ele + M0
            V_fin = V_ele + V0
            N_fin = N_ele + N0
            
            dx_step = L / 199.0
            slope = np.zeros_like(M0)
            for j in range(1, 200): slope[j] = slope[j-1] + 0.5*(M0[j-1]+M0[j])*dx_step/(self.E*self.I)
            v0_load = np.zeros_like(slope)
            for j in range(1, 200): v0_load[j] = v0_load[j-1] + 0.5*(slope[j-1]+slope[j])*dx_step
            v0_load -= v0_load[-1] * xi
            
            y_fin = y_nodes + v0_load
            
            self.x_vals.extend(list(xl + self.nodes[i]))
            self.V_vals.extend(list(V_fin))
            self.M_vals.extend(list(M_fin))
            self.N_vals.extend(list(N_fin))
            self.y_vals.extend(list(y_fin))

# ==============================================================================
# GUI Y DIBUJO ROBUSTO
# ==============================================================================
class FrameApp:
    def __init__(self, root):
        self.root = root
        root.title("Simulador Pórtico 3-DOF")
        root.geometry("1650x950")
        
        self.theme_mode = "Claro"
        self.bg_color = "white"
        
        # Menu Superior de Visualización
        menubar = tk.Menu(root)
        vis_menu = tk.Menu(menubar, tearoff=0)
        vis_menu.add_command(label="Modo Claro", command=lambda: self.set_theme("Claro"))
        vis_menu.add_command(label="Modo Gris", command=lambda: self.set_theme("Gris"))
        vis_menu.add_command(label="Modo Oscuro", command=lambda: self.set_theme("Oscuro"))
        vis_menu.add_command(label="Modo Azul", command=lambda: self.set_theme("Azul"))
        menubar.add_cascade(label="Visualización", menu=vis_menu)
        root.config(menu=menubar)
        
        style = ttk.Style(); style.theme_use('clam')
        style.configure("BoldTitle.TLabelframe.Label", font=("Segoe UI", 10, "bold"))
        
        self.left_panel = ttk.Frame(root, width=540, relief="solid", borderwidth=1)
        self.left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=5, pady=5)
        self.left_panel.pack_propagate(False)
        
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.tab_graficos = ttk.Frame(self.notebook)
        self.tab_tablas = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_graficos, text='Pizarra Gráfica')
        self.notebook.add(self.tab_tablas, text='Reporte Analítico (Tablas)')
        
        # Figura Matplotlib Initialize Once
        self.fig = Figure(figsize=(10, 14))
        self.fig.subplots_adjust(hspace=0.3, top=0.96, bottom=0.04, left=0.05, right=0.95)
        self.axs = self.fig.subplots(5, 1)
        self.twin_axs = [] # To keep track of twinx effectively
        
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.tab_graficos)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.preload_images()
        self.build_tables_tab()
        self.build_left_panel()

    def preload_images(self):
        self.imgs_tk = {}
        self.imgs_mpl = {}
        
        base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
        files = {
             "Logo": "Logo-Modelo.jpg2.jpg",
             "Apoyo en X": "apoyolibre_x-Modelo.jpg",
             "Apoyo en Y": "apoyolibre_y-Modelo.jpg",
             "Fijo": "apoyosimple-Modelo.jpg",
             "Empotramiento": "fijo-Modelo.jpg"
        }
        for k, fname in files.items():
            fpath = os.path.join(base_path, fname)
            if os.path.exists(fpath):
                try:
                    img = Image.open(fpath).convert('RGB')
                    
                    # Auto-Crop whitespace de AutoCAD
                    bg = Image.new(img.mode, img.size, img.getpixel((0, 0)))
                    diff = ImageChops.difference(img, bg)
                    diff = ImageChops.add(diff, diff, 2.0, -100)
                    bbox = diff.getbbox()
                    if bbox: img = img.crop(bbox)
                    
                    if k == "Logo":
                        if img.height > img.width:
                            img = img.rotate(90, expand=True) # Girado para leerse bien
                        ratio = 280 / float(img.width) 
                        t_size = (280, int(img.height * ratio))
                        self.imgs_tk[k] = ImageTk.PhotoImage(img.resize(t_size, Image.Resampling.LANCZOS))
                    else:
                        # Engrosar y oscurecer el lápiz de CAD
                        img = img.convert('L')
                        img = img.filter(ImageFilter.MinFilter(3)) 
                        enhancer = ImageEnhance.Contrast(img)
                        img = enhancer.enhance(3.0)
                        
                        self.imgs_tk[k] = ImageTk.PhotoImage(img.resize((65, 45), Image.Resampling.LANCZOS))
                except Exception as e:
                    print("Error loading image", e)
                    self.imgs_tk[k] = None
            else:
                self.imgs_tk[k] = None
        
    def build_tables_tab(self):
        f1 = ttk.LabelFrame(self.tab_tablas, text="Reacciones en Apoyos (Sistema Global)")
        f1.pack(fill=tk.X, padx=10, pady=5)
        self.tree_reac = ttk.Treeview(f1, columns=('n', 'rx', 'ry', 'mz'), show='headings', height=6)
        for c, t in zip(self.tree_reac['columns'], ['Nodo', 'Rx (kN)', 'Ry (kN) [Arriba+]', 'Mz (kN·m)']): 
            self.tree_reac.heading(c, text=t)
            self.tree_reac.column(c, anchor="center")
        self.tree_reac.pack(fill=tk.X, padx=5, pady=5)

        f2 = ttk.LabelFrame(self.tab_tablas, text="Desplazamientos Nodales Relativos")
        f2.pack(fill=tk.X, padx=10, pady=5)
        self.tree_disp = ttk.Treeview(f2, columns=('n', 'u', 'v', 't'), show='headings', height=6)
        for c, t in zip(self.tree_disp['columns'], ['Nodo', 'u (mm)', 'v (mm)', 'Theta (rad*1e-3)']): 
            self.tree_disp.heading(c, text=t)
            self.tree_disp.column(c, anchor="center")
        self.tree_disp.pack(fill=tk.X, padx=5, pady=5)

    def build_left_panel(self):
        # Master Scrollable Canvas for Left Panel
        self.canvas_scroll = tk.Canvas(self.left_panel, highlightthickness=0)
        self.scr = ttk.Scrollbar(self.left_panel, orient="vertical", command=self.canvas_scroll.yview)
        self.inner_frame = ttk.Frame(self.canvas_scroll)
        self.inner_frame.bind("<Configure>", lambda e: self.canvas_scroll.configure(scrollregion=self.canvas_scroll.bbox("all")))
        self.canvas_scroll.create_window((0, 0), window=self.inner_frame, anchor="nw", width=515) # fix inner width implicitly
        self.canvas_scroll.configure(yscrollcommand=self.scr.set)
        
        self.canvas_scroll.pack(side="left", fill="both", expand=True)
        self.scr.pack(side="right", fill="y")
        
        if getattr(self, 'imgs_tk', {}).get("Logo"):
            self.lf_logo = tk.Frame(self.inner_frame, bg="black")
            self.lf_logo.pack(fill=tk.X, pady=(0, 10))
            tk.Label(self.lf_logo, image=self.imgs_tk["Logo"], bg="black").pack(pady=10)
        
        # 1. Caracterizacion del Material
        mat_frame = ttk.LabelFrame(self.inner_frame, text="Caracterización del Material", padding=10)
        mat_frame.pack(fill=tk.X, pady=5, padx=5)
        r1 = ttk.Frame(mat_frame)
        r1.pack(fill=tk.X)
        ttk.Label(r1, text="Material:").pack(side=tk.LEFT)
        self.mat_v = tk.StringVar(value="Acero")
        c1 = ttk.Combobox(r1, textvariable=self.mat_v, values=["Acero", "Hormigón", "Otro"], width=10, state="readonly")
        c1.pack(side=tk.LEFT, padx=5); c1.bind("<<ComboboxSelected>>", self.on_mat_change)
        ttk.Label(r1, text="E (GPa):").pack(side=tk.LEFT, padx=(5,0))
        self.E_v = tk.StringVar(value="200")
        self.entry_E = ttk.Entry(r1, textvariable=self.E_v, width=8)
        self.entry_E.pack(side=tk.LEFT, padx=5)
        
        r2 = ttk.Frame(mat_frame)
        r2.pack(fill=tk.X, pady=(5,0))
        ttk.Label(r2, text="Inercia (cm4):").pack(side=tk.LEFT)
        self.I_v = tk.StringVar(value="1000")
        ttk.Entry(r2, textvariable=self.I_v, width=10).pack(side=tk.LEFT, padx=5)
        ttk.Label(r2, text="Área (cm2):").pack(side=tk.LEFT, padx=(5,0))
        self.A_v = tk.StringVar(value="100")
        ttk.Entry(r2, textvariable=self.A_v, width=10).pack(side=tk.LEFT, padx=5)

        # 2. Cantidad de vanos
        frm_conf = ttk.LabelFrame(self.inner_frame, text="Cantidad de Vanos", padding=10)
        frm_conf.pack(fill=tk.X, padx=5, pady=5)
        self.n_v = tk.StringVar(value="2")
        ttk.Spinbox(frm_conf, from_=1, to=15, textvariable=self.n_v, width=4, command=self.build_dynamic_grids).pack(side=tk.LEFT)

        # Container for Nodos and Vanos generated dynamically
        self.dyn_frame = ttk.Frame(self.inner_frame)
        self.dyn_frame.pack(fill=tk.X, expand=True)

        # Botón Computar
        btn = tk.Button(self.inner_frame, text="CALCULAR ESTRUCTURA", bg="#2ca02c", fg="white", font=("Segoe UI", 11, "bold"), command=self.solve_and_plot)
        btn.pack(fill=tk.X, pady=15, padx=5, ipady=8)
        
        self.build_dynamic_grids()

    def on_mat_change(self, e):
        v = self.mat_v.get()
        if v == "Acero": self.E_v.set("200"); self.entry_E.configure(state='readonly')
        elif v == "Hormigón": self.E_v.set("30"); self.entry_E.configure(state='readonly')
        else: self.entry_E.configure(state='normal')

    def draw_support_thumb(self, v, canvas):
        canvas.delete("all")
        t = v.get()
        cx, cy, s = 35, 23, 1.3 # Centrado y escalado al nuevo hueco
        if 'Apoyo en Y' in t: 
            canvas.create_polygon(cx, cy-8*s, cx-10*s, cy+8*s, cx+10*s, cy+8*s, outline='black', fill='', width=2)
            canvas.create_oval(cx-8*s, cy+8*s, cx-2*s, cy+14*s, outline='black', width=2)
            canvas.create_oval(cx+2*s, cy+8*s, cx+8*s, cy+14*s, outline='black', width=2)
            canvas.create_line(cx-15*s, cy+15*s, cx+15*s, cy+15*s, width=2)
        elif 'Apoyo en X' in t: 
            canvas.create_polygon(cx+8*s, cy, cx-8*s, cy-10*s, cx-8*s, cy+10*s, outline='black', fill='', width=2)
            canvas.create_oval(cx-14*s, cy-8*s, cx-8*s, cy-2*s, outline='black', width=2)
            canvas.create_oval(cx-14*s, cy+2*s, cx-8*s, cy+8*s, outline='black', width=2)
            canvas.create_line(cx-15*s, cy-15*s, cx-15*s, cy+15*s, width=2)
        elif 'Fijo' in t:
            canvas.create_polygon(cx, cy-10*s, cx-12*s, cy+10*s, cx+12*s, cy+10*s, outline='black', fill='', width=2)
            canvas.create_line(cx-20*s, cy+10*s, cx+20*s, cy+10*s, width=2)
            for i in range(5): canvas.create_line(cx-15*s+i*8*s, cy+10*s, cx-20*s+i*8*s, cy+18*s, width=2)
        elif 'Empotra' in t:
            canvas.create_line(cx, cy-15*s, cx, cy+15*s, width=3)
            for i in range(6): canvas.create_line(cx, cy-12*s+i*5*s, cx-10*s, cy-12*s+i*5*s+8*s, width=2)

    def build_dynamic_grids(self):
        for w in self.dyn_frame.winfo_children(): w.destroy()
        try: n = max(1, int(self.n_v.get()))
        except: return
        
        # 3. Condiciones de contorno
        self.node_vars = []
        lf_nodos = ttk.LabelFrame(self.dyn_frame, text="Condiciones de contorno", padding=5)
        lf_nodos.pack(fill=tk.X, padx=5, pady=5)
        
        for i in range(n+1):
            fr = ttk.Frame(lf_nodos)
            fr.pack(fill=tk.X, pady=2)
            ttk.Label(fr, text=f"N{i}:").pack(side=tk.LEFT)
            opts = ["Voladizo", "Apoyo en Y", "Apoyo en X", "Fijo", "Empotramiento"]
            sv = tk.StringVar(value="Empotramiento" if i==0 else ("Apoyo en Y" if i<n else "Voladizo"))
            c = ttk.Combobox(fr, textvariable=sv, values=opts, width=13, state="readonly")
            c.pack(side=tk.LEFT, padx=3)
            cv = tk.Canvas(fr, width=70, height=48, highlightthickness=0)
            cv.pack(side=tk.LEFT)
            c.bind("<<ComboboxSelected>>", lambda e, v=sv, c=cv: self.draw_support_thumb(v, c))
            self.draw_support_thumb(sv, cv)
            self.node_vars.append(sv)
            
        # 4. Caracterizacion de vanos
        self.span_vars = []
        lf_vanos = ttk.LabelFrame(self.dyn_frame, text="Caracterización de vanos", padding=5)
        lf_vanos.pack(fill=tk.X, padx=5, pady=5)
        
        for i in range(n):
            vf = ttk.LabelFrame(lf_vanos, text=f"  VANO {i+1}  ", style="BoldTitle.TLabelframe")
            vf.configure(labelanchor='n') # Centrado Arriba
            vf.pack(fill=tk.X, pady=5)
            
            r1 = ttk.Frame(vf); r1.pack(fill=tk.X, pady=2)
            ttk.Label(r1, text="Luz").pack(side=tk.LEFT)
            L = tk.StringVar(value="5.0"); ttk.Entry(r1, textvariable=L, width=5).pack(side=tk.LEFT, padx=3)
            ttk.Label(r1, text="[m]").pack(side=tk.LEFT)
            ttk.Label(r1, text="Rótulas:").pack(side=tk.LEFT, padx=(15, 5))
            hL = tk.BooleanVar(value=False); ttk.Checkbutton(r1, text="Izquierda", variable=hL).pack(side=tk.LEFT)
            hR = tk.BooleanVar(value=False); ttk.Checkbutton(r1, text="Derecha", variable=hR).pack(side=tk.LEFT)
            
            r2 = ttk.Frame(vf); r2.pack(fill=tk.X, pady=2)
            ttk.Label(r2, text="Carga distribuida: Inicio").pack(side=tk.LEFT)
            w1 = tk.StringVar(value="10" if i==0 else "0"); ttk.Entry(r2, textvariable=w1, width=5).pack(side=tk.LEFT, padx=3)
            ttk.Label(r2, text="Final").pack(side=tk.LEFT)
            w2 = tk.StringVar(value="10" if i==0 else "0"); ttk.Entry(r2, textvariable=w2, width=5).pack(side=tk.LEFT, padx=3)
            ttk.Label(r2, text="[kN/m]").pack(side=tk.LEFT)
            
            r3 = ttk.Frame(vf); r3.pack(fill=tk.X, pady=2)
            ttk.Label(r3, text="Cargas punt. Ver. Py:").pack(side=tk.LEFT); p_y1=tk.StringVar(value="0"); p_ya1=tk.StringVar(value="0")
            ttk.Entry(r3, textvariable=p_y1, width=4).pack(side=tk.LEFT, padx=3); ttk.Label(r3, text="[kN] a").pack(side=tk.LEFT)
            ttk.Entry(r3, textvariable=p_ya1, width=4).pack(side=tk.LEFT, padx=3); ttk.Label(r3, text="[m] del apoyo").pack(side=tk.LEFT)

            r4 = ttk.Frame(vf); r4.pack(fill=tk.X, pady=2)
            ttk.Label(r4, text="Cargas punt. Hor. Px:").pack(side=tk.LEFT); p_x1=tk.StringVar(value="0"); p_xa1=tk.StringVar(value="0")
            ttk.Entry(r4, textvariable=p_x1, width=4).pack(side=tk.LEFT, padx=3); ttk.Label(r4, text="[kN] a").pack(side=tk.LEFT)
            ttk.Entry(r4, textvariable=p_xa1, width=4).pack(side=tk.LEFT, padx=3); ttk.Label(r4, text="[m] del apoyo").pack(side=tk.LEFT)

            r5 = ttk.Frame(vf); r5.pack(fill=tk.X, pady=2)
            ttk.Label(r5, text="Momentos flectores:").pack(side=tk.LEFT); m1=tk.StringVar(value="0"); ma1=tk.StringVar(value="0")
            ttk.Entry(r5, textvariable=m1, width=4).pack(side=tk.LEFT, padx=3); ttk.Label(r5, text="[kN·m] a").pack(side=tk.LEFT)
            ttk.Entry(r5, textvariable=ma1, width=4).pack(side=tk.LEFT, padx=3); ttk.Label(r5, text="[m] del apoyo").pack(side=tk.LEFT)

            self.span_vars.append((L, hL, hR, w1, w2, p_y1, p_ya1, p_x1, p_xa1, m1, ma1))

    def solve_and_plot(self):
        try: E = float(self.E_v.get()) * 1e9; I = float(self.I_v.get()) * 1e-8; A = float(self.A_v.get()) * 1e-4
        except: return messagebox.showerror("Error", "Error en propiedades mecánicas")
        
        spans = []
        for sv in self.span_vars:
            try: spans.append(float(sv[0].get()))
            except: return messagebox.showerror("Error", "La Luz debe ser numérica")
            
        solver = FrameSolver(spans, E, I, A)
        
        for i in range(solver.N_nodes):
            solver.set_support(i, self.node_vars[i].get())
            
        for i, sv in enumerate(self.span_vars):
            L, hL, hR, w1, w2, py, pya, px, pxa, m, ma = sv
            solver.span_hinges[i] = (hL.get(), hR.get())
            sdl = solver.span_loads[i]
            sdl['w1'] = -float(w1.get()); sdl['w2'] = -float(w2.get())
            if float(py.get()) != 0: sdl['P_y'].append((-float(py.get()), float(pya.get())))
            if float(px.get()) != 0: sdl['P_x'].append((float(px.get()), float(pxa.get())))
            if float(m.get()) != 0: sdl['M'].append((float(m.get()), float(ma.get())))
            
        self.last_solver = solver
        try: solver.solve()
        except Exception as e: return messagebox.showerror("Error Solver", str(e))
        
        self.fill_tables(solver)
        self.draw_graphs(solver)

    def set_theme(self, mode):
        self.theme_mode = mode
        if mode == "Claro": bg = "#f0f0f0"; fg = "black"; ebg = "white"
        elif mode == "Gris": bg = "#444444"; fg = "white"; ebg = "#666666"
        elif mode == "Azul": bg = "#082430"; fg = "white"; ebg = "#113A4D"
        else: bg = "#181818"; fg = "white"; ebg = "#333333"
            
        self.bg_color = bg
        style = ttk.Style()
        style.configure(".", background=bg, foreground=fg, fieldbackground=ebg)
        style.configure("TLabelframe", background=bg, foreground=fg)
        style.configure("TLabelframe.Label", background=bg, foreground=fg)
        style.configure("TFrame", background=bg)
        style.map("TNotebook.Tab", background=[("selected", bg)], foreground=[("selected", fg)])
        
        self.root.config(bg=bg)
        self.canvas_scroll.config(bg=bg)
        if hasattr(self, 'last_solver'):
            self.draw_graphs(self.last_solver)

    def fill_tables(self, solver):
        for i in self.tree_reac.get_children(): self.tree_reac.delete(i)
        for i in self.tree_disp.get_children(): self.tree_disp.delete(i)
        for i in range(solver.N_nodes):
            R = solver.Reactions[3*i: 3*i+3]
            self.tree_reac.insert('', 'end', values=(f"N{i}", f"{R[0]:.2f}", f"{R[1]:.2f}", f"{R[2]:.2f}"))
            D = solver.D[3*i: 3*i+3]
            self.tree_disp.insert('', 'end', values=(f"N{i}", f"{D[0]*1000:.3f}", f"{D[1]*1000:.3f}", f"{D[2]*1000:.3f}"))

    def draw_nms(self, ax, V_array, x_array, N_spans, PTS, max_v, formatter, color):
        ap = []; T_X = (x_array[-1]-x_array[0]) * 0.05
        def an(val, ex, ey, is_up):
            for (xa, ya) in ap:
                if abs(ex-xa)<T_X and abs(ey-ya)<0.15*max_v: return
            
            va_align = 'bottom' if is_up else 'top'
            off_y = 3 if is_up else -3
            if abs(val) < 1e-4:
                va_align = 'center'
                off_y = 0
            
            ax.annotate(formatter.format(val), (ex,ey), xytext=(0, off_y), textcoords="offset points", ha='center', va=va_align, fontsize=8, fontweight='bold', color=color, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.5))
            ap.append((ex, ey))
            
        for i in range(N_spans):
            ins, ine = i*PTS, i*PTS+(PTS-1)
            an(V_array[ins], x_array[ins], V_array[ins], V_array[ins]>0)
            an(V_array[ine], x_array[ine], V_array[ine], V_array[ine]>0)
            sin = V_array[ins+10:ine-10]
            if len(sin)>0:
                mx = ins+10+np.argmax(sin); mn = ins+10+np.argmin(sin)
                if abs(V_array[mx]-V_array[ins])>0.1*max_v: an(V_array[mx], x_array[mx], V_array[mx], V_array[mx]>0)
                if abs(V_array[mn]-V_array[ins])>0.1*max_v: an(V_array[mn], x_array[mn], V_array[mn], V_array[mn]>0)

    def draw_schema(self, ax, solver, s):
        c_line = "white" if self.theme_mode in ["Gris", "Oscuro", "Azul"] else "black"
        bg_col = self.bg_color if self.theme_mode == "Claro" else ("#333333" if self.theme_mode == "Gris" else ("#082430" if self.theme_mode == "Azul" else "#111111"))
        
        ax.plot([0, solver.nodes[-1]], [0, 0], '-', color=c_line, lw=2, zorder=5)
        for i, n in enumerate(solver.nodes):
            sv = self.node_vars[i].get()
            if 'Empotra' in sv:
                ax.plot([n, n], [-s, s], '-', color=c_line, lw=3, zorder=6)
                for y in np.linspace(-s, s, 5): ax.plot([n, n-0.2*s if i==0 else n+0.2*s], [y, y-0.2*s], '-', color=c_line, lw=1, zorder=6)
            elif 'Fijo' in sv:
                ax.plot([n, n-0.3*s, n+0.3*s, n], [0, -0.6*s, -0.6*s, 0], '-', color=c_line, lw=2, zorder=6)
                for x in np.linspace(n-0.4*s, n+0.4*s, 5): ax.plot([x, x-0.15*s], [-0.6*s, -0.8*s], '-', color=c_line, lw=1, zorder=6)
            elif 'Y' in sv: 
                ax.plot([n, n-0.3*s, n+0.3*s, n], [0, -0.5*s, -0.5*s, 0], '-', color=c_line, lw=2, zorder=6)
                ax.add_patch(plt.Circle((n-0.15*s, -0.6*s), 0.1*s, ec=c_line, fc=bg_col, zorder=6))
                ax.add_patch(plt.Circle((n+0.15*s, -0.6*s), 0.1*s, ec=c_line, fc=bg_col, zorder=6))
                for x in np.linspace(n-0.4*s, n+0.4*s, 5): ax.plot([x, x-0.15*s], [-0.7*s, -0.9*s], '-', color=c_line, lw=1, zorder=6)
            elif 'X' in sv: 
                ax.plot([n, n-0.5*s, n-0.5*s, n], [0, -0.3*s, 0.3*s, 0], '-', color=c_line, lw=2, zorder=6)
                ax.add_patch(plt.Circle((n-0.6*s, -0.15*s), 0.1*s, ec=c_line, fc=bg_col, zorder=6))
                ax.add_patch(plt.Circle((n-0.6*s, 0.15*s), 0.1*s, ec=c_line, fc=bg_col, zorder=6))
                for y in np.linspace(-0.4*s, 0.4*s, 5): ax.plot([n-0.7*s, n-0.9*s], [y, y-0.15*s], '-', color=c_line, lw=1, zorder=6)
                
        for i in range(solver.N_spans):
            hL, hR = solver.span_hinges[i]
            if hL: ax.add_patch(plt.Circle((solver.nodes[i], 0), 0.1*s, ec=c_line, fc=bg_col, zorder=8))
            if hR: ax.add_patch(plt.Circle((solver.nodes[i+1], 0), 0.1*s, ec=c_line, fc=bg_col, zorder=8))

    def draw_graphs(self, slv):
        # Limpieza absoluta de la fig para no superponer ejes Twin
        self.fig.clf()
        self.axs = self.fig.subplots(5, 1)
        for ax in self.axs: ax.axis('off'); ax.set_frame_on(False)
        
        mpl_bg = "white" if self.theme_mode == "Claro" else ("#333333" if self.theme_mode == "Gris" else ("#082430" if self.theme_mode == "Azul" else "#111111"))
        txt_fg = "black" if self.theme_mode == "Claro" else "white"
        
        self.fig.patch.set_facecolor(mpl_bg)
        for ax in self.axs: 
            ax.set_facecolor(mpl_bg)
            ax.tick_params(colors=txt_fg)
            for sp in ax.spines.values(): sp.set_edgecolor(txt_fg)
        
        x = np.array(slv.x_vals)
        Ltot = x[-1]
        xlims = (-Ltot*0.05, Ltot*1.05)
        
        s = Ltot / 15.0 
        
        self.axs[0].set_title("Esquema Estructural y de Cargas", fontsize=10, fontweight='bold', pad=10, color=txt_fg)
        self.draw_schema(self.axs[0], slv, s=s)
        self.axs[0].set_ylim(-2.5*s, 2.5*s); self.axs[0].set_xlim(xlims)
        
        max_dist_load = 1e-4
        for i in range(slv.N_spans): max_dist_load = max(max_dist_load, abs(slv.span_loads[i]['w1']), abs(slv.span_loads[i]['w2']))
        
        # CARGAS DIBUJADAS EN AXS 0
        for i in range(slv.N_spans):
            w1 = -slv.span_loads[i]['w1']; w2 = -slv.span_loads[i]['w2'] 
            if w1!=0 or w2!=0:
                nL, nR = slv.nodes[i], slv.nodes[i+1]
                
                yw1 = (abs(w1)/max_dist_load) * 1.5 * s * np.sign(w1) if w1!=0 else 0
                yw2 = (abs(w2)/max_dist_load) * 1.5 * s * np.sign(w2) if w2!=0 else 0
                
                self.axs[0].plot([nL, nR], [yw1, yw2], 'r-', lw=1.5, zorder=4)
                for x_w in np.linspace(nL, nR, max(3, int((nR-nL)*2))):
                    y_curr = yw1 + (yw2 - yw1) * (x_w - nL)/(nR - nL)
                    if abs(y_curr) > 0.05*s:
                        self.axs[0].annotate("", xy=(x_w, 0), xytext=(x_w, y_curr), arrowprops=dict(arrowstyle="-|>", color="red", lw=1.0, facecolor="red"), zorder=4)
                self.axs[0].text((nL+nR)/2, max(yw1, yw2) + 0.3*s*np.sign(w1+w2), f"{w1}~{w2} kN/m", color='#ff4444' if self.theme_mode!="Claro" else 'darkred', ha='center', fontsize=8)

            ld = slv.span_loads[i]
            for Py, a in ld['P_y']:
                Py_UI = -Py
                x_P = slv.nodes[i] + a
                yl = 1.5 * s * np.sign(Py_UI)
                self.axs[0].annotate("", xy=(x_P, 0), xytext=(x_P, yl), arrowprops=dict(facecolor="blue", edgecolor="blue", width=2, headwidth=8), zorder=8)
                self.axs[0].text(x_P, yl + 0.3*s*np.sign(Py_UI), f"{Py_UI} kN", color='blue', ha='center', fontsize=9)
            
            for Px, a in ld['P_x']:
                x_P = slv.nodes[i] + a
                self.axs[0].annotate("", xy=(x_P, 0), xytext=(x_P - 0.8*s*np.sign(Px), 0), arrowprops=dict(facecolor="green", edgecolor="green", width=2, headwidth=8), zorder=8)
                self.axs[0].text(x_P - 0.9*s*np.sign(Px), 0.4*s, f"{Px} kN", color='green', ha='center', fontsize=9)
                
            for M, a in ld['M']:
                x_M = slv.nodes[i] + a
                c_mm = "#ff66ff" if self.theme_mode != "Claro" else "purple"
                
                if M < 0:
                    xy_head = (x_M + 0.3*s, 0.15*s)
                    xy_tail = (x_M - 0.3*s, 0.15*s)
                    self.axs[0].annotate("", xy=xy_head, xytext=xy_tail, arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", connectionstyle="arc3,rad=-1.7", color=c_mm, lw=2.5, facecolor=c_mm), zorder=8)
                else:
                    xy_head = (x_M - 0.3*s, 0.15*s)
                    xy_tail = (x_M + 0.3*s, 0.15*s)
                    self.axs[0].annotate("", xy=xy_head, xytext=xy_tail, arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", connectionstyle="arc3,rad=1.7", color=c_mm, lw=2.5, facecolor=c_mm), zorder=8)
                    
                self.axs[0].text(x_M, 1.3*s, f"{M} kN·m", color=c_mm, ha='center', fontsize=9)

        def brighten(ch):
            if self.theme_mode == "Claro": return ch
            return {'#2ca02c':'#55ff55', '#d62728':'#ff6666', '#1f77b4':'#66b3ff', '#9467bd':'#dfa6ff'}.get(ch, ch)

        def plt_diag(ax, arr, color_hex, title, mult=1.0, fmt="{:.1f}", invert_sign=False):
            c_draw = brighten(color_hex)
            ax.set_title(title, fontsize=10, fontweight='bold', color=c_draw, pad=10)
            pl = -arr*mult if invert_sign else arr*mult
            mx = max(1e-5, np.max(np.abs(pl)))
            
            at = ax.twinx(); at.axis('off')
            at.set_ylim(-2.5*s, 2.5*s); at.set_xlim(xlims)
            self.draw_schema(at, slv, s=s)

            ax.plot(x, pl, '-', color=c_draw, lw=1.2, zorder=3)
            ax.fill_between(x, pl, 0, color=c_draw, alpha=0.3 if self.theme_mode != "Claro" else 0.2, zorder=2)
            ax.set_ylim(-mx*1.4, mx*1.4); ax.set_xlim(xlims)
            self.draw_nms(ax, pl, x, slv.N_spans, 200, mx, fmt, c_draw)

        plt_diag(self.axs[1], np.array(slv.V_vals), '#2ca02c', "Cortante V (kN)")
        plt_diag(self.axs[2], np.array(slv.M_vals), '#d62728', "Momento Flector M (kN·m)", invert_sign=True) 
        plt_diag(self.axs[3], np.array(slv.N_vals), '#1f77b4', "Esfuerzo Axial N (kN) [+ Tracción / - Compresión]") 
        plt_diag(self.axs[4], np.array(slv.y_vals), '#9467bd', "Deformada Elástica y (mm)", mult=1000)

        self.fig.tight_layout()
        self.canvas.draw()

if __name__ == "__main__":
    r = tk.Tk()
    r.columnconfigure(0, weight=1); r.rowconfigure(0, weight=1)
    app = FrameApp(r)
    try: r.mainloop()
    except: pass
