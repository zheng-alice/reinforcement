import numpy as np
import tkinter as tk
import threading
import os
from math import sin, cos, copysign, log10, tanh

# GUI constants
HEIGHT, WIDTH = 400, 800
H, W = 80, 100  # Cart
PPM = 200       # Pixels per meter
PAD = 50

# End conditions
TH_MAX = np.pi / 4
X_MAX = 2

# Simulation parameters
F1, F2 = 5e-2, 2e-4     # Default friction
DT, GOAL = 0.01, 10

class Cartpole:
    """
    Single inverted pendulum on a driveable cart.

    Sources:
    Barto, Sutton, and Anderson, 1983
    """

    class GUI(threading.Thread):
        """Display cartpole."""

        # TODO: integrate with human controller

        def __init__(self, world, delay=25):
            """
            Render the gridworld.

            world : The environment to render.
            delay : Time (ms) between frames.
            """
            self.world = world
            self.delay = delay
            self.agent = None
            self.P = 2*world.l*PPM      # Pole length
            self.T = 30*world.m/world.l # Pole thickness
            scale = lambda x: 1 + tanh(log10(x)/4)
            self.K = self.T*scale(world.mu_c/F1)    # Knob width
            self.F = 3*scale(world.mu_p/F2)         # Floor thickness
            threading.Thread.__init__(self)
            self.start()

        def close(self):
            """Close the window."""
            self.root.quit()

        def callback(self):
            """Shut down driver and self."""
            os._exit(0)

        def run(self):
            """Create window and start update cycle."""
            self.root = tk.Tk()
            self.root.title("Cartpole")
            self.root.protocol("WM_DELETE_WINDOW", self.callback)

            self.canvas = tk.Canvas(self.root,
                width = WIDTH + 2*PAD,
                height = HEIGHT + 2*PAD)
            self.canvas.pack()

            # Floor
            y = PAD + HEIGHT - H//2
            self.canvas.create_line(PAD, y, PAD + WIDTH, y, width=self.F)

            #self.canvas.bind_all('<Key>', self.push)
            self.root.after(self.delay, self.update)
            self.root.mainloop()

        def update(self):
            """Update cycle: render if changed."""
            self.root.after(self.delay, self.update)
            
            if self.agent is not None:
                for part in self.agent:
                    self.canvas.delete(part)

            # Cart
            x = PAD + WIDTH//2 + PPM * self.world.x
            y = PAD + HEIGHT - H//2
            cart = self.canvas.create_rectangle(x-W//2, y-H//2, x+W//2, y+H//2, fill="gray")

            # Pole
            P, T, K = self.P, self.T, self.K
            c, s = cos(self.world.th), sin(self.world.th)
            pole = self.canvas.create_polygon((
                (x-T*c-T*s, y+T*c-T*s),
                (x-T*c+P*s, y-P*c-T*s),
                (x+T*c+P*s, y-P*c+T*s),
                (x+T*c-T*s, y+T*c+T*s)),
                outline="black", fill="brown")
            knob = self.canvas.create_oval(x-K, y-K, x+K, y+K, fill="yellow")
            self.agent = (cart, pole, knob)

    def reset(self):
        """Move agent to beginning position."""
        self.x, self.x_t, self.th, self.th_t = np.random.uniform(-0.1, 0.1, size=4)
        self.time = 0

    def __init__(self, mass=1.0, length=1.0, frict1=1.0, frict2=1.0,
                 semi=True, linear=False, render=False):
        """
        TODO
        """                                   
        self.g = 9.8        # Gravity (m/s2)
        self.m_c = 1.0      # Mass of cart (kg)
        self.m = mass/10    # Mass of pole (kg)
        self.l = length/2   # Half-length of pole (m)
        self.mu_c = F1 * frict1   # Friction of cart on track
        self.mu_p = F2 * frict2   # Friction of pole on cart
        self.semi = semi        # Semi-implicit Euler
        self.linear = linear    # Linearized update
        self.gui = self.GUI(self) if render else None
        self.reset()

    def state(self):
        """Current state of the environment."""
        return tanh(5*self.x), tanh(self.x_t), tanh(5*self.th), tanh(self.th_t)

    def actions(self):
        """Single control with number of quantizations."""
        return 3.0

    def angle_accel(self, F):
        """Compute angular acceleration of pole."""
        globals().update(self.__dict__)
        return (
            (g * th +
                (-F - m*l*th_t**2*th + copysign(mu_c,x_t)) / (m_c+m) -
                (mu_p*th_t) / (m*l)) /
            (l * (4/3 - m/(m_c+m)))
        if self.linear else
            (g * sin(th) +
                ((-F - m*l*th_t**2*sin(th) + copysign(mu_c,x_t)) / (m_c+m)) * cos(th) -
                 (mu_p*th_t) / (m*l)) /
            (l * (4/3 - (m*cos(th)**2)/(m_c+m)))
        )

    def accel(self, F, th_tt):
        """Compute acceleration of cart on track."""
        globals().update(self.__dict__)
        return (
            (F + m*l*(th_t**2*th-th_tt) - copysign(mu_c,x_t)) / (m_c + m)
        if self.linear else
            (F + m*l*(th_t**2*sin(th)-th_tt*cos(th)) - copysign(mu_c,x_t)) / (m_c + m)
        )
    
    def step(self, action):
        """Perform action and receive a reward."""
        if hasattr(action, 'item'):
            action = action.item()
        if isinstance(action, float):
            assert -1.0 <= action <= 1.0
        elif isinstance(action, int):
            assert action < int(self.actions())
            action = 2 * action / (self.actions()-1) - 1
        self.time += DT
        action = 50*action
        prev = self.th

        # Differential equations
        th_tt = self.angle_accel(action)
        x_tt = self.accel(action, th_tt)

        # Euler update
        if self.semi:
            self.x_t += DT * x_tt
            self.x += DT * self.x_t
            self.th_t += DT * th_tt
            self.th += DT * self.th_t
        else:
            self.x += DT * self.x_t
            self.x_t += DT * x_tt
            self.th += DT * self.th_t
            self.th_t += DT * th_tt 
        
        return (-10 if self.done() else 1) * DT

    def done(self):
        """Whether a goal state is reached."""
        return not (
            -TH_MAX < self.th < TH_MAX and
            -X_MAX < self.x < X_MAX and
            not self.converged())

    def converged(self):
        """Whether the maximum time is reached."""
        return self.time > GOAL
