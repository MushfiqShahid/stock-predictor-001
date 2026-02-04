import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np  # <-- Import NumPy

# --------------------------
# Nodes
# --------------------------
nodes = [
    "Data",
    "HMM",
    "Feature Construction",
    "LSTM",
    "MC Dropout",
    "Multi−Horizon Forecast"
]

# --------------------------
# Configuration
# --------------------------
box_width = 3
box_height = 0.5
vertical_spacing = 1.5  # desired center-to-center distance between boxes
x_position = 5
arrow_linewidth = 1.5

# --------------------------
# Calculate y positions using NumPy (float steps allowed)
# --------------------------
n = len(nodes)
# Start from top, move down with exact spacing
y_positions = np.arange(n*vertical_spacing, 0, -vertical_spacing)

# --------------------------
# Create figure
# --------------------------
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(0, 10)
ax.set_ylim(0, max(y_positions) + vertical_spacing)
ax.axis('off')  # hide axes

# --------------------------
# Function to draw oval box
# --------------------------
def draw_oval(ax, x, y, text):
    box = FancyBboxPatch(
        (x - box_width/2, y - box_height/2),
        box_width,
        box_height,
        boxstyle="round,pad=0.3",
        edgecolor="black",
        facecolor="lightblue"
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

# --------------------------
# Draw all nodes
# --------------------------
for y, text in zip(y_positions, nodes):
    draw_oval(ax, x_position, y, text)

# --------------------------
# Draw arrows between nodes
# --------------------------
for i in range(len(y_positions) - 1):
    ax.annotate(
        '',
        xy=(x_position, y_positions[i+1] + box_height/2),   # bottom of next box
        xytext=(x_position, y_positions[i] - box_height/2), # top of current box
        arrowprops=dict(arrowstyle='->', lw=arrow_linewidth)
    )

# --------------------------
# Show plot
# --------------------------
plt.tight_layout()
plt.show()
