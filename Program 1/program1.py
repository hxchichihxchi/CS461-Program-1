"""
AI Search Algorithms Visualization Tool
- Implementation of Depth First Search (DFS), Breadth First Search (BFS), Iterative Deepening Depth Search (IDDFS), A*, and Greedy Search Algorithms
- Visualizes search process on a graph of cities loaded from given datasets, as well as randomly seed based generated grid graphs with obstacles.
- Interactive GUI with animation controls, node hover information, and batch mode comparison of algorithms.
"""

import tkinter as tk
from tkinter import ttk
import math
import heapq
import time
import tracemalloc
import random
import csv

# ---------------------------
# DATA LOADING
# ---------------------------
coordinates = {}
adjacencies = {}

with open("dataset1/coordinates.csv", "r") as f:
    for line in f:
        city_name, long, lat = line.strip().split(",")
        # store as (lat, long) flipped earlier you used (lat,long)
        coordinates[city_name] = (float(lat), float(long))

with open("dataset1/adjacencies.txt", "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        city_name, neighbor = parts[0], parts[1]
        adjacencies.setdefault(city_name, set()).add(neighbor)
        adjacencies.setdefault(neighbor, set()).add(city_name)

def generate_grid_graph(size, obstacle_density, seed=None):
    """
    Generate a grid graph with obstacles.
    
    Args:
        size: Grid will be size x size
        obstacle_density: Float 0-1, percentage of cells that are obstacles
        seed: Random seed for reproducibility
    
    Returns:
        coordinates dict: {node_name: (x, y)}
        adjacencies dict: {node_name: set of neighbors}
    """
    if seed is not None:
        random.seed(seed)
    
    coords = {}
    adjs = {}
    
    # Generate all grid positions
    obstacles = set()
    
    # First, decide which cells are obstacles
    for i in range(size):
        for j in range(size):
            if random.random() < obstacle_density:
                obstacles.add((i, j))
    
    # Now create nodes for non-obstacle cells
    for i in range(size):
        for j in range(size):
            if (i, j) not in obstacles:
                node_name = f"{i}_{j}"
                coords[node_name] = (i, j)  # Grid Coordinates
                adjs[node_name] = set()
    
    # Connect adjacent cells (4-connectivity: up, down, left, right; Manhattan)
    for i in range(size):
        for j in range(size):
            if (i, j) in obstacles:
                continue
            
            node_name = f"{i}_{j}"
            
            # Check 4 neighbors
            neighbors = [
                (i-1, j),  # up
                (i+1, j),  # down
                (i, j-1),  # left
                (i, j+1)   # right
            ]
            
            for ni, nj in neighbors:
                # Check if neighbor is valid (in bounds and not obstacle)
                if 0 <= ni < size and 0 <= nj < size and (ni, nj) not in obstacles:
                    neighbor_name = f"{ni}_{nj}"
                    adjs[node_name].add(neighbor_name)
    
    return coords, adjs

def load_dataset2():
    coords = {}
    adjs = {}

    # Load nodes (coordinates)
    with open("dataset2/KC_Metro_100_Cities___Nodes.csv", newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            city = row['city'].strip()
            lat = float(row['lat'])
            lon = float(row['lon'])
            coords[city] = (lat, lon)
            adjs[city] = set()

    # Load edges (adjacencies)
    with open("dataset2/KC_Metro_100_Cities___Edges.csv", newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            from_city = row['from'].strip()
            to_city = row['to'].strip()
            if from_city in adjs and to_city in adjs:
                adjs[from_city].add(to_city)
                adjs[to_city].add(from_city)

    return coords, adjs
# ---------------------------
# HELPERS
# ---------------------------
def euclidean(a, b, coords_dict=None):
    """Calculate Euclidean distance between two nodes."""
    if coords_dict is None:
        coords_dict = coordinates
    x1, y1 = coords_dict[a]
    x2, y2 = coords_dict[b]
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

# ---------------------------
# SEARCH ALGORITHMS
# ---------------------------
""" Depth First Search - explores as deep as possible using a stack """
def dfs(start, goal, adjacencies, coords_dict=None):
    if coords_dict is None:
        coords_dict = coordinates
    stack = [start]
    visited = set()
    parent = {start: None}
    g_score = {start: 0.0}
    steps = []

    while stack:
        current = stack.pop()
        steps.append((current, list(stack), visited.copy()))
        if current == goal:
            # reconstruct path
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = parent.get(node)
            return path[::-1], steps, parent, g_score
        if current not in visited:
            visited.add(current)
            for neighbor in sorted(adjacencies[current] - visited, reverse=True):
                parent[neighbor] = current
                # accumulate Euclidean distance as g
                g_score[neighbor] = g_score[current] + euclidean(current, neighbor, coords_dict)
                stack.append(neighbor)
    return None, steps, parent, g_score

""" Breadth First Search - explores layer by layer using a queue """
def bfs(start, goal, adjacencies, coords_dict=None):
    if coords_dict is None:
        coords_dict = coordinates
    queue = [start]
    visited = set()
    parent = {start: None}
    g_score = {start: 0.0}
    steps = []

    while queue:
        current = queue.pop(0)
        steps.append((current, list(queue), visited.copy()))
        if current == goal:
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = parent.get(node)
            return path[::-1], steps, parent, g_score
        if current not in visited:
            visited.add(current)
            for neighbor in sorted(adjacencies[current] - visited):
                if neighbor not in parent:
                    parent[neighbor] = current
                    g_score[neighbor] = g_score[current] + euclidean(current, neighbor, coords_dict)
                queue.append(neighbor)
    return None, steps, parent, g_score

""" Iterative Deepening Depth Search - combines DFS with depth limits """
def iddfs(start, goal, adjacencies, max_depth=None, coords_dict=None):
    if coords_dict is None:
        coords_dict = coordinates
    if max_depth is None:
        max_depth = len(adjacencies)

    steps_total = []
    final_parent = {start: None}
    final_g = {start: 0.0}

    def dls(node, goal, depth, visited, parent, g_score):
        steps = []
        steps.append((node, [], visited.copy()))
        if node == goal:
            path = []
            n = goal
            while n is not None:
                path.append(n)
                n = parent.get(n)
            return path[::-1], steps, parent, g_score
        if depth == 0:
            return None, steps, parent, g_score
        visited.add(node)
        for neighbor in sorted(adjacencies[node] - visited):
            # if neighbor not set, set parent/g_score for this depth-limited run
            if neighbor not in parent:
                parent[neighbor] = node
                g_score[neighbor] = g_score.get(node, 0.0) + euclidean(node, neighbor, coords_dict)
            res_path, substeps, p2, g2 = dls(neighbor, goal, depth - 1, visited, parent, g_score)
            steps.extend(substeps)
            if res_path:
                return res_path, steps, parent, g_score
        visited.remove(node)
        return None, steps, parent, g_score

    for depth in range(1, max_depth + 1):
        visited = set()
        parent = {start: None}
        g_score = {start: 0.0}
        res_path, steps, parent, g_score = dls(start, goal, depth, visited, parent, g_score)
        steps_total.extend(steps)
        # keep last parent/g_score for hover info even if not successful
        final_parent = parent
        final_g = g_score
        if res_path:
            return res_path, steps_total, final_parent, final_g
    return None, steps_total, final_parent, final_g

""" Greedy Search - uses a priority queue (min-heap) ordered by heuristic (Euclidean distance to goal)"""
def greedy(start, goal, adjacencies, coords_dict=None):
    if coords_dict is None:
        coords_dict = coordinates
    open_list = [(euclidean(start, goal, coords_dict), start)]  # FIXED
    visited = set()
    parent = {start: None}
    g_score = {start: 0.0}
    steps = []

    while open_list:
        _, current = heapq.heappop(open_list)
        steps.append((current, [n for _, n in open_list], visited.copy()))
        if current == goal:
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = parent.get(node)
            return path[::-1], steps, parent, g_score
        if current not in visited:
            visited.add(current)
            for neighbor in sorted(adjacencies[current] - visited):
                if neighbor not in parent:
                    parent[neighbor] = current
                    g_score[neighbor] = g_score[current] + euclidean(current, neighbor, coords_dict)
                heapq.heappush(open_list, (euclidean(neighbor, goal, coords_dict), neighbor))
    return None, steps, parent, g_score

""" A* Search - uses a priority queue (min-heap) ordered by f(n) = g(n) + h(n) """
def a_star(start, goal, adjacencies, coords_dict=None):
    if coords_dict is None:
        coords_dict = coordinates
    open_list = [(euclidean(start, goal, coords_dict), start)]
    g_score = {start: 0.0}
    parent = {start: None}
    visited = set()
    steps = []

    while open_list:
        _, current = heapq.heappop(open_list)
        steps.append((current, [n for _, n in open_list], visited.copy()))
        if current == goal:
            path = []
            node = goal
            while node is not None:
                path.append(node)
                node = parent.get(node)
            return path[::-1], steps, parent, g_score
        if current not in visited:
            visited.add(current)
            for neighbor in sorted(adjacencies[current]):
                tentative = g_score[current] + euclidean(current, neighbor, coords_dict)
                if neighbor not in g_score or tentative < g_score[neighbor]:
                    g_score[neighbor] = tentative
                    parent[neighbor] = current
                    heapq.heappush(open_list, (tentative + euclidean(neighbor, goal, coords_dict), neighbor))
    return None, steps, parent, g_score

# ---------------------------
# VISUALIZATION
# ---------------------------
NODE_RADIUS = 5

class GraphVisualizer:
    """ GUI Element of the Program: UI Element and Widgets """
    def __init__(self, master, coordinates, adjacencies):
        self.master = master
        self.coordinates = coordinates
        self.adjacencies = adjacencies

        # Save original preset data, reloads when switching back from random graph generator
        self.preset_coordinates = coordinates.copy()
        self.preset_adjacencies = {k: v.copy() for k, v in adjacencies.items()}

        # TOP FRAME: Graph selection controls (MOVE THIS UP HERE)
        self.graph_controls_frame = tk.Frame(master)
        self.graph_controls_frame.pack(side="top", fill="x", padx=5, pady=5)

        tk.Label(self.graph_controls_frame, text="Graph Type:").pack(side="left", padx=(4,2))
        self.graph_type_var = tk.StringVar(value="Preset")
        self.graph_type_menu = ttk.Combobox(self.graph_controls_frame, textvariable=self.graph_type_var, 
                                            values=["Preset", "Random Grid"], width=12, state="readonly")
        self.graph_type_menu.pack(side="left", padx=2)
        self.graph_type_menu.bind("<<ComboboxSelected>>", self.on_graph_type_change)

        # Dataset selector (only shows in Preset mode)
        tk.Label(self.graph_controls_frame, text=" | Dataset:").pack(side="left", padx=(12,2))
        self.dataset_var = tk.StringVar(value="Dataset 1")
        self.dataset_menu = ttk.Combobox(self.graph_controls_frame, textvariable=self.dataset_var,
                                        values=["Dataset 1", "Dataset 2"], width=10, state="readonly")
        self.dataset_menu.pack(side="left", padx=2)
        self.dataset_menu.bind("<<ComboboxSelected>>", self.on_dataset_change)

        # Random graph controls (initially hidden)
        tk.Label(self.graph_controls_frame, text="Size:").pack(side="left", padx=(12,2))
        self.grid_size_var = tk.StringVar(value="15")
        self.grid_size_entry = tk.Entry(self.graph_controls_frame, textvariable=self.grid_size_var, width=5)
        self.grid_size_entry.pack(side="left", padx=2)

        tk.Label(self.graph_controls_frame, text="Obstacle %:").pack(side="left", padx=(8,2))
        self.obstacle_density_var = tk.StringVar(value="0.2")
        self.obstacle_density_entry = tk.Entry(self.graph_controls_frame, textvariable=self.obstacle_density_var, width=5)
        self.obstacle_density_entry.pack(side="left", padx=2)

        tk.Label(self.graph_controls_frame, text="Seed:").pack(side="left", padx=(8,2))
        self.seed_var = tk.StringVar(value="42")
        self.seed_entry = tk.Entry(self.graph_controls_frame, textvariable=self.seed_var, width=8)
        self.seed_entry.pack(side="left", padx=2)

        self.generate_button = tk.Button(self.graph_controls_frame, text="Generate Graph", command=self.on_generate_graph)
        self.generate_button.pack(side="left", padx=(8,2))

        # Store references to random graph widgets for show/hide
        self.random_graph_widgets = [
            self.grid_size_entry, self.obstacle_density_entry, self.seed_entry, self.generate_button
        ]
        # Start with them hidden
        for widget in self.random_graph_widgets:
            widget.pack_forget()

        # Top container: canvas on left, sidebar on right
        self.top_frame = tk.Frame(master)
        self.top_frame.pack(side="top", fill="both", expand=True)

        # Canvas frame (left)
        self.canvas_frame = tk.Frame(self.top_frame)
        self.canvas_frame.pack(side="left", fill="both", expand=True)

        # Sidebar frame (right)
        self.sidebar_frame = tk.Frame(self.top_frame, width=260)
        self.sidebar_frame.pack(side="right", fill="y")
        
        # Color key
        self.color_key_frame = tk.LabelFrame(self.sidebar_frame, text="Node Color Key", padx=5, pady=5)
        self.color_key_frame.pack(pady=(5, 10), padx=5, fill="x")
        self.setup_color_key()

        # Canvas inside canvas_frame
        self.canvas = tk.Canvas(self.canvas_frame, width=900, height=700, bg="white")
        self.canvas.pack(fill="both", expand=True, padx=5, pady=5)

        # Sidebar contents (open list display + node info)
        tk.Label(self.sidebar_frame, text="Open List / Frontier").pack(pady=(8,0))
        self.open_list_box = tk.Listbox(self.sidebar_frame, width=35, height=20)
        self.open_list_box.pack(padx=6, pady=6, fill="y")

        tk.Label(self.sidebar_frame, text="Node Info").pack(pady=(8,0))
        self.node_info_label = tk.Label(self.sidebar_frame, text="Hover a node after running a search.", justify="left", anchor="nw")
        self.node_info_label.pack(padx=6, pady=6, fill="both", expand=False)

        # Metrics display
        tk.Label(self.sidebar_frame, text="Run Metrics").pack(pady=(16,0))
        self.metrics_label = tk.Label(self.sidebar_frame, text="Run an algorithm to see metrics.", 
                                    justify="left", anchor="nw", font=("Arial", 9))
        self.metrics_label.pack(padx=6, pady=6, fill="both", expand=False)

        # Initialize metrics storage
        self.last_metrics = None

        # Bottom controls frame
        self.controls_frame = tk.Frame(master)
        self.controls_frame.pack(side="bottom", fill="x", padx=5, pady=5)

        # Controls
        tk.Label(self.controls_frame, text="Start:").pack(side="left", padx=(4,2))
        self.start_var = tk.StringVar(value=list(self.coordinates.keys())[0])
        self.start_menu = ttk.Combobox(self.controls_frame, textvariable=self.start_var, values=list(self.coordinates.keys()), width=20)
        self.start_menu.pack(side="left", padx=2)

        tk.Label(self.controls_frame, text="Goal:").pack(side="left", padx=(8,2))
        self.goal_var = tk.StringVar(value=list(self.coordinates.keys())[1])
        self.goal_menu = ttk.Combobox(self.controls_frame, textvariable=self.goal_var, values=list(self.coordinates.keys()), width=20)
        self.goal_menu.pack(side="left", padx=2)

        tk.Label(self.controls_frame, text="Algorithm:").pack(side="left", padx=(8,2))
        self.algo_var = tk.StringVar(value="DFS")
        self.algo_menu = ttk.Combobox(self.controls_frame, textvariable=self.algo_var, values=["DFS", "BFS", "IDDFS", "Greedy", "A*"], width=10)
        self.algo_menu.pack(side="left", padx=2)

        self.run_button = tk.Button(self.controls_frame, text="Run", command=self.on_run)
        self.run_button.pack(side="left", padx=(8,4))

        self.play_button = tk.Button(self.controls_frame, text="Play", command=self.play)
        self.play_button.pack(side="left", padx=2)

        self.pause_button = tk.Button(self.controls_frame, text="Pause", command=self.pause)
        self.pause_button.pack(side="left", padx=2)

        self.reset_button = tk.Button(self.controls_frame, text="Reset", command=self.reset)
        self.reset_button.pack(side="left", padx=2)

        tk.Label(self.controls_frame, text="Speed:").pack(side="left", padx=(12,2))
        self.speed_slider = tk.Scale(self.controls_frame, from_=10, to=2000, orient="horizontal", command=self.update_speed, length=200)
        self.speed_slider.set(500)
        self.speed_slider.pack(side="left", padx=2)

        # Batch mode controls
        tk.Label(self.controls_frame, text=" | Batch:").pack(side="left", padx=(16,2))

        # Algorithm selection checkboxes
        self.batch_algos = {
            'DFS': tk.BooleanVar(value=True),
            'BFS': tk.BooleanVar(value=True),
            'Greedy': tk.BooleanVar(value=True),
            'A*': tk.BooleanVar(value=True),
            'IDDFS': tk.BooleanVar(value=False)  # Default off because it's slow
        }

        for algo_name, var in self.batch_algos.items():
            cb = tk.Checkbutton(self.controls_frame, text=algo_name, variable=var)
            cb.pack(side="left", padx=1)

        self.batch_button = tk.Button(self.controls_frame, text="Run Batch (5x)", command=self.on_batch_run)
        self.batch_button.pack(side="left", padx=(4,2))

        # Internal state
        self.node_items = {}          # city -> canvas item id
        self.item_to_city = {}        # canvas item id -> city
        self.steps = []
        self.current_step = 0
        self.animation_running = False
        self.path = []
        self.path_lines = []
        self.current_parent = {}
        self.current_g = {}
        self.current_goal = None

        self.info_label = tk.Label(self.canvas_frame, text="", anchor="nw", justify="left")
        self.info_label.place(x=8, y=8)

        self.draw_graph()

    def draw_graph(self):
        # Clear canvas
        self.canvas.delete("all")
        self.node_items.clear()
        self.item_to_city.clear()

        xs = [x for x, y in self.coordinates.values()]
        ys = [y for x, y in self.coordinates.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        canvas_w = int(self.canvas.winfo_reqwidth() or 900)
        canvas_h = int(self.canvas.winfo_reqheight() or 700)

        self.scale_x = (canvas_w - 120) / (max_x - min_x) if max_x != min_x else 1
        self.scale_y = (canvas_h - 120) / (max_y - min_y) if max_y != min_y else 1
        s = min(self.scale_x, self.scale_y)
        self.scale_x = self.scale_y = s

        self.offset_x = 60 - min_x * self.scale_x
        self.offset_y = 60 + (max_y * self.scale_y)  # flip

        # draw edges
        for city, neighbors in self.adjacencies.items():
            x1, y1 = self.transform(*self.coordinates[city])
            for neighbor in neighbors:
                x2, y2 = self.transform(*self.coordinates[neighbor])
                self.canvas.create_line(x1, y1, x2, y2, fill="lightgrey")

        # draw nodes and labels, also bind hover
        for city, (x, y) in self.coordinates.items():
            cx, cy = self.transform(x, y)
            item = self.canvas.create_oval(cx - NODE_RADIUS, cy - NODE_RADIUS, cx + NODE_RADIUS, cy + NODE_RADIUS, fill="grey", outline="black")
            self.node_items[city] = item
            self.item_to_city[item] = city
            self.canvas.create_text(cx, cy - NODE_RADIUS - 8, text=city, font=("Arial", 9), fill='black')

            # bind hover events
            self.canvas.tag_bind(item, "<Enter>", lambda e, c=city: self.on_node_hover(c))
            self.canvas.tag_bind(item, "<Leave>", lambda e: self.on_node_leave())

    def setup_color_key(self):
        """Creates the static color key in the sidebar."""
        
        # Colors match those used in update_step
        color_map = {
            "Current Node (Expanded)": "orange",
            "Frontier / Open List": "yellow",
            "Visited / Closed List": "lightblue",
            "Unvisited": "grey",
            "Path (Line Color)": "green" 
        }

        # Use a nested frame for better alignment
        key_content_frame = tk.Frame(self.color_key_frame)
        key_content_frame.pack(fill="x")

        for description, color in color_map.items():
            row = tk.Frame(key_content_frame)
            row.pack(fill="x", pady=1)

            # Color box
            color_box = tk.Canvas(row, width=15, height=15, bg=color, highlightthickness=1, highlightbackground="black")
            color_box.pack(side="left", padx=(5, 5))

            # Description label
            tk.Label(row, text=description, anchor="w").pack(side="left", fill="x", expand=True)

    # Making node positions match/similar to real coordinates on canvas
    def transform(self, x, y):
        return x * self.scale_x + self.offset_x, self.offset_y - y * self.scale_y

    def reset(self):
        self.animation_running = False
        self.current_step = 0
        self.steps = []
        self.path = []
        self.current_parent = {}
        self.current_g = {}
        self.current_goal = None
        for line_id in self.path_lines:
            try:
                self.canvas.delete(line_id)
            except Exception:
                pass
        self.path_lines = []
        self.open_list_box.delete(0, tk.END)
        self.info_label.config(text="")
        self.node_info_label.config(text="Hover a node after running a search.")
        for city in self.node_items:
            self.canvas.itemconfig(self.node_items[city], fill="grey")

    """ Animation Controls - Run, Play, Pause, Speed """
    def play(self):
        if not self.steps:
            return
        self.animation_running = True
        self.update_step()

    def pause(self):
        self.animation_running = False

    def update_speed(self, val):
        self.speed = max(10, int(val))

    def update_step(self):
        if self.current_step >= len(self.steps):
            # finished drawing path
            if self.path:
                for i in range(len(self.path) - 1):
                    c1, c2 = self.path[i], self.path[i + 1]
                    x1, y1 = self.transform(*self.coordinates[c1])
                    x2, y2 = self.transform(*self.coordinates[c2])
                    line_id = self.canvas.create_line(x1, y1, x2, y2, width=3, fill="green")
                    self.path_lines.append(line_id)
                self.info_label.config(text=f"Path: {self.path}\nSteps: {len(self.steps)}")
            
            # Update metrics display
            if self.last_metrics:
                m = self.last_metrics
                metrics_text = (
                    f"Algorithm: {m['algorithm']}\n"
                    f"Time: {m['time']:.4f}s\n"
                    f"Memory: {m['peak_memory_kb']:.2f} KB\n"
                    f"Nodes Expanded: {m['nodes_expanded']}\n"
                    f"Path Length: {m['path_length']}\n"
                    f"Path Cost: {m['path_cost']:.3f}"
                )
                self.metrics_label.config(text=metrics_text)
            
            self.animation_running = False
            return

        current, frontier, visited = self.steps[self.current_step]

        for city in self.node_items:
            color = "grey"
            if city in visited:
                color = "lightblue"
            if city == current:
                color = "orange"
            if city in frontier:
                color = "yellow"
            self.canvas.itemconfig(self.node_items[city], fill=color)

        # update open list box
        self.open_list_box.delete(0, tk.END)
        if isinstance(frontier, list) or isinstance(frontier, tuple):
            for it in frontier:
                display_text = str(it)
                if self.algo_var.get() in ["A*", "Greedy"] and it in self.current_g:
                    gval = self.current_g.get(it, 0.0)
                    hval = euclidean(it, self.current_goal, self.coordinates)
                    fval = gval + hval
                    display_text = f"{it}  g={gval:.2f}  h={hval:.2f}  f={fval:.2f}"
                self.open_list_box.insert(tk.END, display_text)
        else:
            try:
                for it in list(frontier):
                    display_text = str(it)
                    if self.algo_var.get() in ["A*", "Greedy"] and it in self.current_g:
                        gval = self.current_g.get(it, 0.0)
                        hval = euclidean(it, self.current_goal, self.coordinates)
                        fval = gval + hval
                        display_text = f"{it}  g={gval:.2f}  h={hval:.2f}  f={fval:.2f}"
                    self.open_list_box.insert(tk.END, display_text)
            except Exception:
                pass

        self.info_label.config(text=f"Step: {self.current_step}  Current: {current}")
        self.current_step += 1
        if self.animation_running:
            delay_ms = max(10, 2000 - self.speed_slider.get())
            self.master.after(delay_ms, self.update_step)

    def on_run(self):
        algo_name = self.algo_var.get()
        start = self.start_var.get()
        goal = self.goal_var.get()
        if start not in self.coordinates or goal not in self.coordinates:
            self.info_label.config(text="Invalid start/goal selection")
            return

        # Start benchmarking
        tracemalloc.start()
        start_time = time.perf_counter()
        
        # pick algorithm and get extended return (path, steps, parent, g)
        if algo_name == "DFS":
            path, steps, parent, g = dfs(start, goal, self.adjacencies, self.coordinates)
        elif algo_name == "BFS":
            path, steps, parent, g = bfs(start, goal, self.adjacencies, self.coordinates)
        elif algo_name == "IDDFS":
            path, steps, parent, g = iddfs(start, goal, self.adjacencies, coords_dict=self.coordinates)
        elif algo_name == "Greedy":
            path, steps, parent, g = greedy(start, goal, self.adjacencies, self.coordinates)
        elif algo_name == "A*":
            path, steps, parent, g = a_star(start, goal, self.adjacencies, self.coordinates)
        else:
            path, steps, parent, g = None, [], {}, {}
        
        # End benchmarking
        end_time = time.perf_counter()
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        # Calculate metrics
        elapsed_time = end_time - start_time
        nodes_expanded = len(steps)
        path_length = len(path) if path else 0
        path_cost = sum(euclidean(path[i], path[i+1], self.coordinates) 
                        for i in range(len(path)-1)) if path and len(path) > 1 else 0.0
        
        # Store metrics for display
        self.last_metrics = {
            'algorithm': algo_name,
            'time': elapsed_time,
            'peak_memory_kb': peak_mem / 1024,
            'nodes_expanded': nodes_expanded,
            'path_length': path_length,
            'path_cost': path_cost,
            'start': start,
            'goal': goal
        }
        
        # Print to console (for your report)
        print("\n" + "="*50)
        print(f"Algorithm: {algo_name}")
        print(f"Start: {start} → Goal: {goal}")
        print(f"Time: {elapsed_time:.4f} seconds")
        print(f"Peak Memory: {peak_mem / 1024:.2f} KB")
        print(f"Nodes Expanded: {nodes_expanded}")
        print(f"Path Length: {path_length} nodes")
        print(f"Path Cost: {path_cost:.3f}")
        print("="*50)
        
        # reset visual state, store parents/g and play
        self.reset()
        self.path = path or []
        self.steps = steps or []
        self.current_parent = parent or {}
        self.current_g = g or {}
        self.current_goal = goal
        if not self.path:
            self.info_label.config(text="No path found.")
        else:
            self.play()
    
    def on_batch_run(self):
        """Run selected algorithms multiple times and display comparison"""
        import statistics
        
        start = self.start_var.get()
        goal = self.goal_var.get()
        
        if start not in self.coordinates or goal not in self.coordinates:
            self.info_label.config(text="Invalid start/goal selection")
            return
        
        # Get selected algorithms
        selected_algos = [name for name, var in self.batch_algos.items() if var.get()]
        
        if not selected_algos:
            self.info_label.config(text="No algorithms selected for batch run")
            return
        
        self.info_label.config(text="Running batch comparison...")
        self.master.update()  # Force UI update
        
        results = {}
        num_runs = 5
        
        # Run each selected algorithm 5 times
        for algo_name in selected_algos:
            times = []
            memories = []
            nodes_expanded_list = []
            path_lengths = []
            path_costs = []
            
            for run in range(num_runs):
                tracemalloc.start()
                start_time = time.perf_counter()
                
                # Run algorithm
                if algo_name == "DFS":
                    path, steps, parent, g = dfs(start, goal, self.adjacencies, self.coordinates)
                elif algo_name == "BFS":
                    path, steps, parent, g = bfs(start, goal, self.adjacencies, self.coordinates)
                elif algo_name == "IDDFS":
                    path, steps, parent, g = iddfs(start, goal, self.adjacencies, coords_dict=self.coordinates)
                elif algo_name == "Greedy":
                    path, steps, parent, g = greedy(start, goal, self.adjacencies, self.coordinates)
                elif algo_name == "A*":
                    path, steps, parent, g = a_star(start, goal, self.adjacencies, self.coordinates)
                
                end_time = time.perf_counter()
                current_mem, peak_mem = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                
                # Collect metrics
                times.append(end_time - start_time)
                memories.append(peak_mem / 1024)  # KB
                nodes_expanded_list.append(len(steps))
                path_lengths.append(len(path) if path else 0)
                
                if path and len(path) > 1:
                    cost = sum(euclidean(path[i], path[i+1], self.coordinates) for i in range(len(path)-1))
                    path_costs.append(cost)
                else:
                    path_costs.append(0.0)
            
            # Calculate statistics
            results[algo_name] = {
                'time_mean': statistics.mean(times),
                'time_std': statistics.stdev(times) if len(times) > 1 else 0,
                'memory_mean': statistics.mean(memories),
                'memory_std': statistics.stdev(memories) if len(memories) > 1 else 0,
                'nodes_mean': statistics.mean(nodes_expanded_list),
                'nodes_std': statistics.stdev(nodes_expanded_list) if len(nodes_expanded_list) > 1 else 0,
                'path_length': path_lengths[0],  # Same for all runs
                'path_cost': path_costs[0],  # Same for all runs
                'optimal': path_costs[0] if path_costs[0] > 0 else None
            }
        
        # Find optimal path cost
        optimal_cost = min([r['path_cost'] for r in results.values() if r['path_cost'] > 0], default=None)
        
        # Print results table to console
        print("\n" + "="*80)
        print("BATCH COMPARISON RESULTS")
        print(f"Graph: {len(self.coordinates)} nodes, Start: {start}, Goal: {goal}")
        print(f"Runs per algorithm: {num_runs}")
        print("="*80)
        print(f"{'Algorithm':<10} {'Time (s)':<20} {'Memory (KB)':<20} {'Nodes Exp.':<15} {'Path':<8} {'Optimal'}")
        print("-"*80)
        
        for algo_name, r in results.items():
            time_str = f"{r['time_mean']:.4f} ± {r['time_std']:.4f}"
            mem_str = f"{r['memory_mean']:.1f} ± {r['memory_std']:.1f}"
            nodes_str = f"{r['nodes_mean']:.0f} ± {r['nodes_std']:.0f}"
            path_str = f"{r['path_length']}"
            
            # Check if optimal
            is_optimal = "✓" if optimal_cost and abs(r['path_cost'] - optimal_cost) < 0.01 else "✗"
            
            print(f"{algo_name:<10} {time_str:<20} {mem_str:<20} {nodes_str:<15} {path_str:<8} {is_optimal}")
        
        print("="*80)
        
        # Display in UI metrics panel
        metrics_text = "BATCH RESULTS:\n"
        for algo_name, r in results.items():
            is_optimal = "✓" if optimal_cost and abs(r['path_cost'] - optimal_cost) < 0.01 else "✗"
            metrics_text += f"\n{algo_name}: {r['time_mean']:.4f}s, {r['nodes_mean']:.0f} nodes, Opt:{is_optimal}"
        
        self.metrics_label.config(text=metrics_text, font=("Courier", 8))
        self.info_label.config(text="Batch comparison complete! See console for full results.")

    """ Node Hover Info Display """
    def on_node_hover(self, city):
        # Show node info in sidebar. If a run happened, show parent and g. Always show h to currently selected goal.
        goal = self.current_goal or self.goal_var.get()
        info_lines = [f"Node: {city}"]
        # parent
        parent = self.current_parent.get(city, None)
        info_lines.append(f"Parent: {parent if parent is not None else 'N/A'}")
        # g
        if city in self.current_g:
            gval = self.current_g[city]
            info_lines.append(f"g(n): {gval:.3f}")
        else:
            # try to compute g by walking parent chain if possible
            gval = None
            if city in self.current_parent:
                # compute by chaining parents until start or None
                try:
                    acc = 0.0
                    node = city
                    while self.current_parent.get(node) is not None:
                        p = self.current_parent[node]
                        acc += euclidean(p, node, self.coordinates)
                        node = p
                    gval = acc
                    info_lines.append(f"g(n) [computed]: {gval:.3f}")
                    # store for future
                    self.current_g[city] = gval
                except Exception:
                    info_lines.append("g(n): N/A")
            else:
                info_lines.append("g(n): N/A")
        # h
        try:
            hval = euclidean(city, goal, self.coordinates)
            info_lines.append(f"h(n) -> {goal}: {hval:.3f}")
        except Exception:
            info_lines.append("h(n): N/A")
        # f
        if city in self.current_g:
            fval = self.current_g[city] + euclidean(city, goal, self.coordinates)
            info_lines.append(f"f(n)=g+h: {fval:.3f}")
        else:
            info_lines.append("f(n): N/A")

        self.node_info_label.config(text="\n".join(info_lines))

    def on_node_leave(self):
        self.node_info_label.config(text="")
    
    def on_graph_type_change(self, event=None):
        """Show/hide random graph controls based on selection"""
        graph_type = self.graph_type_var.get()
        
        if graph_type == "Random Grid":
            # Show random graph controls
            for widget in self.random_graph_widgets:
                widget.pack(side="left", padx=2)
        else:
            # Hide random graph controls
            for widget in self.random_graph_widgets:
                widget.pack_forget()
            
            # Restore preset graph
            self.coordinates = self.preset_coordinates.copy()
            self.adjacencies = {k: v.copy() for k, v in self.preset_adjacencies.items()}
            
            # Update dropdowns
            node_list = sorted(self.coordinates.keys())
            self.start_menu['values'] = node_list
            self.goal_menu['values'] = node_list
            if node_list:
                self.start_var.set(node_list[0])
                self.goal_var.set(node_list[1] if len(node_list) > 1 else node_list[0])
            
            # Redraw
            self.reset()
            self.draw_graph()
            self.info_label.config(text="Switched to preset city graph")

    def on_generate_graph(self):
        """Generate a new random grid graph"""
        try:
            size = int(self.grid_size_var.get())
            obstacle_density = float(self.obstacle_density_var.get())
            seed = int(self.seed_var.get())
            
            # Validate inputs
            if size < 3 or size > 50:
                self.info_label.config(text="Error: Size must be between 3 and 50")
                return
            if obstacle_density < 0 or obstacle_density > 0.9:
                self.info_label.config(text="Error: Obstacle % must be between 0 and 0.9")
                return
                
            # Generate the graph
            new_coords, new_adjs = generate_grid_graph(size, obstacle_density, seed)
            
            if len(new_coords) == 0:
                self.info_label.config(text="Error: Generated graph has no valid nodes (too many obstacles)")
                return
            
            # Update the visualizer's graph data
            self.coordinates = new_coords
            self.adjacencies = new_adjs
            
            # Update the start/goal dropdowns with new node names
            node_list = sorted(self.coordinates.keys())
            self.start_menu['values'] = node_list
            self.goal_menu['values'] = node_list
            self.start_var.set(node_list[0])
            self.goal_var.set(node_list[-1])  # Set goal to opposite corner
            
            # Redraw the graph
            self.reset()
            self.draw_graph()
            self.info_label.config(text=f"Generated {size}x{size} grid with {len(new_coords)} nodes (seed: {seed})")
            
        except ValueError:
            self.info_label.config(text="Error: Invalid input values")
    
    def on_dataset_change(self, event=None):
        """Load different preset dataset"""
        dataset = self.dataset_var.get()
        
        if dataset == "Dataset 1":
            # Load dataset1 (original format)
            coords = {}
            with open("dataset1/coordinates.csv", "r") as f:
                for line in f:
                    city_name, long, lat = line.strip().split(",")
                    coords[city_name] = (float(lat), float(long))
            
            adjs = {}
            with open("dataset1/adjacencies.txt", "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    city_name, neighbor = parts[0], parts[1]
                    adjs.setdefault(city_name, set()).add(neighbor)
                    adjs.setdefault(neighbor, set()).add(city_name)
        
        else:  # Dataset 2
            coords, adjs = load_dataset2()
        
        # Update
        self.coordinates = coords
        self.adjacencies = adjs
        self.preset_coordinates = coords.copy()
        self.preset_adjacencies = {k: v.copy() for k, v in adjs.items()}
        
        # Update UI
        node_list = sorted(self.coordinates.keys())
        self.start_menu['values'] = node_list
        self.goal_menu['values'] = node_list
        if node_list:
            self.start_var.set(node_list[0])
            self.goal_var.set(node_list[-1] if len(node_list) > 1 else node_list[0])
        
        # Redraw
        self.reset()
        self.draw_graph()
        self.info_label.config(text=f"Loaded {dataset}")

# ---------------------------
# MAIN
# ---------------------------
def main():
    root = tk.Tk()
    root.title("Graph Search Visualizer (Hover Node Info)")

    visualizer = GraphVisualizer(root, coordinates, adjacencies)
    root.mainloop()

if __name__ == "__main__":
    main()
