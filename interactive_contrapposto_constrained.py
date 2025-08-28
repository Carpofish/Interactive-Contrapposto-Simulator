# interactive_contrapposto_constrained.py
# Interactive + constrained transformable sigmoid S-curve for contrapposto
# Drag the colored dots (Shoulder, Waist, Hip, Knee). The curve respects
# proportion and angle constraints so it remains human-plausible.

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

# --------------------------- User's sigmoid ----------------------------------
def p_sigmoid0(x, vertical=0.25, horizontal=1.0, k=2.5, b=0.0):
    """
    Base formula (your p(x)):
        p(x) = vertical / (1 + exp(k * ( ln(x/(horizontal-x)) + b )))
    Domain: x in (0, horizontal)
    """
    x = np.asarray(x, dtype=float)
    eps = np.finfo(float).eps * 1e2
    x = np.clip(x, eps, horizontal - eps)
    return vertical / (1.0 + np.exp(k * (np.log(x / (horizontal - x)) + b)))

def p_sigmoid_centered(y, center=0.0, vertical=0.25, horizontal=1.0, k=2.5, b=0.0):
    """Lateral center shift so the curve can cross x=0 freely."""
    return center + p_sigmoid0(y, vertical=vertical, horizontal=horizontal, k=k, b=b)

# ------------------------- Proportion constraints ----------------------------
# Fractions of total height (H = knee y)
HS_FMIN, HS_FMAX = 0.11, 0.14
SW_FMIN, SW_FMAX = 0.25, 0.33
WH_FMIN, WH_FMAX = 0.10, 0.16
HK_FMIN, HK_FMAX = 0.27, 0.36

# Angle limits (deg) by region (soft penalties)
THETA_MAX_TOP   = np.deg2rad(35.0)  # shoulder -> waist
THETA_MAX_MID   = np.deg2rad(40.0)  # waist -> hip
THETA_MAX_LOW   = np.deg2rad(25.0)  # hip -> knee

# Drag limits in x (meters-ish, arbitrary units consistent with curve)
X_DRAG_MIN, X_DRAG_MAX = -0.65, 0.65

# Bounds for fitted parameters [center, vertical, k, b]
PARAM_LOWER = np.array([ -0.65, 0.05, 0.5, -2.0 ])
PARAM_UPPER = np.array([  0.65, 0.45, 6.0,  2.0 ])

# --------------------------- Helpers -----------------------------------------
def fit_params_with_angle_penalty(y_pts, x_pts, H):
    """
    Fit [center, vertical, k, b] so p_sigmoid_centered(y_i) ~= x_i, while
    softly penalizing excessive tilt |atan(dx/dy)| beyond the envelope.
    """
    y_pts = np.asarray(y_pts, float)
    x_pts = np.asarray(x_pts, float)

    x_span = max(0.05, np.ptp(x_pts))
    x_mid  = 0.5 * (np.max(x_pts) + np.min(x_pts))
    p0 = np.array([x_mid, min(0.30, max(0.10, x_span)), 2.5, 0.0])

    y_grid = np.linspace(0.0, H, 300)

    def theta_limit(y):
        yf = y / H
        # piecewise: 0..waist(~0.4), waist..hip(~0.52), hip..knee
        # transition near 0.40 and 0.52 to avoid hard discontinuities
        if yf < 0.40:
            return THETA_MAX_TOP
        elif yf < 0.52:
            return THETA_MAX_MID
        else:
            return THETA_MAX_LOW

    def residuals(p):
        c, v, k, b = p
        # data-term residuals (x-fit)
        r_data = p_sigmoid_centered(y_pts, c, v, H, k, b) - x_pts

        # soft angle penalties on the sampled curve
        xg = p_sigmoid_centered(y_grid, c, v, H, k, b)
        # numerical slope (dx/dy)
        slope = np.gradient(xg, y_grid)
        theta = np.arctan(np.abs(slope))  # absolute tilt vs vertical
        theta_cap = np.array([theta_limit(y) for y in y_grid])
        over = np.clip(theta - theta_cap, 0.0, None)  # rad over the cap
        # convert to residuals: a modest weight keeps the fit responsive but safe
        w = 0.35
        r_pen = w * over

        # Penalty for excessive end steepness (avoid near-vertical at top/bottom)
        end_theta_cap = np.deg2rad(20.0)
        r_end = 0.5 * np.array([
            max(0.0, np.abs(theta[0])  - end_theta_cap),
            max(0.0, np.abs(theta[-1]) - end_theta_cap)
        ])

        return np.concatenate([r_data, r_pen, r_end])

    sol = least_squares(residuals, p0, bounds=(PARAM_LOWER, PARAM_UPPER), max_nfev=2000)
    return sol.x  # center, vertical, k, b

def clamp(val, lo, hi):
    return max(lo, min(hi, val))

def clamp_points_to_proportions(xs, ys):
    """
    Enforce proportion ranges by clamping y-positions consistently.
    ys are in order: shoulder, waist, hip, knee.
    Returns adjusted xs, ys (xs also clamped to lateral range).
    """
    xs = [clamp(x, X_DRAG_MIN, X_DRAG_MAX) for x in xs]
    sh, wa, hi, kn = ys

    # First, knee (H) must be consistent with hip through HK range:
    # H in [ hi / (1 - HK_FMAX),  hi / (1 - HK_FMIN) ]
    H_min = hi / (1.0 - HK_FMAX)
    H_max = hi / (1.0 - HK_FMIN)
    kn = clamp(kn, H_min, H_max)
    H = kn

    # Shoulder range from H
    sh = clamp(sh, HS_FMIN * H, HS_FMAX * H)

    # Waist range relative to shoulder
    wa = clamp(wa, sh + SW_FMIN * H, sh + SW_FMAX * H)

    # Hip range relative to waist
    hi = clamp(hi, wa + WH_FMIN * H, wa + WH_FMAX * H)

    # Recompute knee again with new hip (still within HK band)
    H_min = hi / (1.0 - HK_FMAX)
    H_max = hi / (1.0 - HK_FMIN)
    kn = clamp(kn, H_min, H_max)
    H = kn

    return xs, [sh, wa, hi, kn], H

# ------------------------------- GUI bits ------------------------------------
class DraggableDot:
    def __init__(self, ax, x, y, label, color, idx, on_changed):
        self.ax = ax
        self.dot, = ax.plot([x], [y], 'o', color=color, ms=8, picker=5, label=label)
        self.text = ax.text(x + 0.02, y, label, va='center', fontsize=9)
        self.idx = idx
        self.on_changed = on_changed
        self._press = False
        c = self.dot.figure.canvas
        self.cidp = c.mpl_connect('button_press_event', self._on_press)
        self.cidm = c.mpl_connect('motion_notify_event', self._on_move)
        self.cidr = c.mpl_connect('button_release_event', self._on_release)

    def get_xy(self):
        return float(self.dot.get_xdata()[0]), float(self.dot.get_ydata()[0])

    def set_xy(self, x, y):
        self.dot.set_data([x], [y])
        self.text.set_position((x + 0.02, y))

    def _contains(self, event):
        contains, _ = self.dot.contains(event)
        return contains

    def _on_press(self, event):
        if event.inaxes == self.ax and self._contains(event):
            self._press = True

    def _on_move(self, event):
        if not self._press or event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        x = clamp(event.xdata, X_DRAG_MIN, X_DRAG_MAX)
        y = max(0.0, event.ydata)  # y is always downward positive here
        self.set_xy(x, y)
        self.on_changed(self)

    def _on_release(self, event):
        if not self._press:
            return
        self._press = False
        self.on_changed(self)

class App:
    def __init__(self):
        # Initial points (reasonable contrapposto)
        H = 0.84
        sh = 0.12
        wa = sh + 0.29
        hi = wa + 0.12
        kn = H
        xs = [0.28, 0.18, 0.08, 0.02]
        ys = [sh, wa, hi, kn]

        self.fig, self.ax = plt.subplots(figsize=(7.5, 10))
        self.ax.set_title("Drag the dots — interactive sigmoid spine (constrained)")
        self.ax.set_xlabel("x (lateral)")
        self.ax.set_ylabel("y (downward)")
        self.ax.invert_yaxis()
        self.ax.grid(True, alpha=0.25)

        # Guides
        self.h_guides = {
            'shoulder': self.ax.axhline(sh, linewidth=1, alpha=0.35),
            'waist':    self.ax.axhline(wa, linewidth=1, alpha=0.35),
            'hip':      self.ax.axhline(hi, linewidth=1, alpha=0.35),
            'knee':     self.ax.axhline(kn, linewidth=1, alpha=0.35),
        }

        # Curve
        self.curve_line, = self.ax.plot([], [], lw=2)

        # Proportion brackets
        self.left_x = -0.25
        self.br_lines = {
            'SW': self.ax.plot([self.left_x, self.left_x], [sh, wa], lw=1.6, color='#8e44ad')[0],
            'WH': self.ax.plot([self.left_x, self.left_x], [wa, hi], lw=1.6, color='#27ae60')[0],
            'HK': self.ax.plot([self.left_x, self.left_x], [hi, kn], lw=1.6, color='#2980b9')[0],
        }
        self.br_texts = {
            'SW': self.ax.text(self.left_x-0.02, 0.5*(sh+wa), '', ha='right', va='center', rotation=90, fontsize=9),
            'WH': self.ax.text(self.left_x-0.02, 0.5*(wa+hi), '', ha='right', va='center', rotation=90, fontsize=9),
            'HK': self.ax.text(self.left_x-0.02, 0.5*(hi+kn), '', ha='right', va='center', rotation=90, fontsize=9),
        }

        # Head
        self.head_line, = self.ax.plot([], [], color='#8B4513', lw=2)

        # Draggables
        colors = ['#d35400', '#2ecc71', '#e74c3c', '#8e44ad']
        labels = ['Shoulder', 'Waist', 'Hip', 'Knee']
        self.dots = []
        for i, (x, y, lab, col) in enumerate(zip(xs, ys, labels, colors)):
            self.dots.append(DraggableDot(self.ax, x, y, lab, col, i, self._on_change))

        # Bounds
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.set_xlim(-0.7, 0.75)
        self.ax.set_ylim(kn + 0.15, -0.08)

        # First draw
        self._recompute_and_redraw()

        # Keys
        self.fig.canvas.mpl_connect('key_press_event', self._on_key)

    def _on_key(self, event):
        if event.key == 's':
            self.fig.savefig("interactive_contrapposto_constrained.png", dpi=220, bbox_inches='tight')
            print("Saved to interactive_contrapposto_constrained.png")

    def _on_change(self, who):
        self._recompute_and_redraw()

    def _get_points(self):
        xs = []
        ys = []
        for d in self.dots:
            x, y = d.get_xy()
            xs.append(x); ys.append(y)
        return xs, ys

    def _recompute_and_redraw(self):
        xs, ys = self._get_points()
        # Clamp to human-like proportions and x bounds
        xs, ys, H = clamp_points_to_proportions(xs, ys)

        # Write back clamped positions
        for d, x, y in zip(self.dots, xs, ys):
            d.set_xy(x, y)

        sh, wa, hi, kn = ys

        # Update guides and brackets
        for key, yv in [('shoulder', sh), ('waist', wa), ('hip', hi), ('knee', kn)]:
            self.h_guides[key].set_ydata([yv, yv])

        self.br_lines['SW'].set_ydata([sh, wa])
        self.br_lines['WH'].set_ydata([wa, hi])
        self.br_lines['HK'].set_ydata([hi, kn])

        self.br_texts['SW'].set_position((self.left_x-0.02, 0.5*(sh+wa)))
        self.br_texts['WH'].set_position((self.left_x-0.02, 0.5*(wa+hi)))
        self.br_texts['HK'].set_position((self.left_x-0.02, 0.5*(hi+kn)))

        self.br_texts['SW'].set_text(f"SW = {wa-sh:.3f}")
        self.br_texts['WH'].set_text(f"WH = {hi-wa:.3f}")
        self.br_texts['HK'].set_text(f"HK = {kn-hi:.3f}")

        # Fit sigmoid parameters with angle penalties
        center, vertical, k, b = fit_params_with_angle_penalty(
            np.array([sh, wa, hi, kn]), np.array(xs), H
        )

        # Resample curve and draw
        y_curve = np.linspace(0, H, 900)
        x_curve = p_sigmoid_centered(y_curve, center, vertical, H, k, b)
        self.curve_line.set_data(x_curve, y_curve)

        # Head (radius ~ HS*0.5)
        r = max(0.02, min(0.5, 0.5 * sh))
        t = np.linspace(0, 2*np.pi, 240)
        self.head_line.set_data(xs[0] + r*np.cos(t), (sh - r) + r*np.sin(t))

        self.fig.canvas.draw_idle()

if __name__ == "__main__":
    App()
    print("Drag the dots. Proportions and bend angles are constrained.")
    print("Press 's' to save a PNG.")
    plt.show()
