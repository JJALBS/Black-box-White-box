import casadi as ca
import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad

# Tank dimension
MAX_H = 8.5 # cm
LENGTH = 4 # cm
VALVE_HEIGHT = 1.5 # cm
AREA = LENGTH**2 # cm2

# Outlet tuning dimension
R_OUTTER = 0.95 # cm
R_INNER = 0.52 # cm
RIM_THICKNESS = (R_OUTTER - R_INNER)/2 # cm

# Model 
class FirstPrincipleModelwithCasadiParamEstimatio:
    def __init__(self, pred_x0:bool):
        self.pred_x0 = pred_x0

        # parameters 
        self.a = ca.MX.sym("Area") 
        self.vin = ca.MX.sym("pump feed") 
        self.cv1 = ca.MX.sym("valve coefficient - 1") 
        self.cv2 = ca.MX.sym("valve coefficient - 2") 
        self.sg = ca.MX.sym("specific gravity") 
        self.rho = ca.MX.sym("rho") 
        self.g = ca.MX.sym("gravity") 
        self.n = ca.MX.sym("unit conversion") 
        self.p = ca.vertcat(self.a, self.vin, self.cv1, self.cv2, self.sg, self.rho, self.g, self.n) 

        # states 
        self.h1 = ca.MX.sym("h1") 
        self.h2 = ca.MX.sym("h2") 

        # output variables (dependent variables) 
        self.delP1_raw = self.rho * self.g * (self.h1 - VALVE_HEIGHT)
        self.delP2_raw = self.rho * self.g * (self.h2 - VALVE_HEIGHT)
        self.delP1_eff = ca.fmax(0, self.delP1_raw)
        self.delP2_eff = ca.fmax(0, self.delP2_raw) 
        self.vout1 = ca.if_else(self.delP1_raw > 0, self.cv1 * self.n * ca.sqrt(self.delP1_raw / self.sg), 0) # cm^3/s 
        self.vout2 = ca.if_else(self.delP2_raw > 0, self.cv2 * self.n * ca.sqrt(self.delP2_raw / self.sg), 0) 
        self.h1dot = (self.vin - self.vout1)/self.a 
        self.h2dot = (self.vout1 - self.vout2)/self.a 
        self.ode = {"x": ca.vertcat(self.h1, self.h2), "p": self.p, "ode": ca.vertcat(self.h1dot, self.h2dot)} 

        # helper function to evaluate outlet variables from h 
        self.outlet_fun = ca.Function("outlet_fun", 
                                      [self.h1, self.h2, self.p], 
                                      [self.delP1_raw, self.delP1_eff, self.vout1, self.delP2_raw, self.delP2_eff, self.vout2], 
                                      ["h1", "h2", "p"], 
                                      ["delP1_raw", "delP1_eff", "vout1", "delP2_raw", "delP2_eff", "vout2"])
        
        # parameter values 
        self.a_val = AREA
        self.sg_val = 1 
        self.rho_val = 1
        self.g_val = 981 
        self.n_val = 3785.41*10/(60*ca.sqrt(6894.76*1000))
        
        # creating initial ouput lists
        self.time_traj = [0]
        self.h1_traj = []
        self.h2_traj = []
        self.vin_traj = []
        self.mv_traj = []

    def multi_exp_param_estimation(self, cv, time, u, silent: bool = False):
        opti = ca.Opti()
        n_traj = cv.shape[0]

        # declaring decision vairbles
        cv1 = opti.variable()
        cv2 = opti.variable()
        if self.pred_x0:
            X0 = opti.variable(2, n_traj)

        J_data = 0

        for i in range(n_traj):
            vin_val = MAX_F0*u[i]
            p_val = ca.vertcat(self.a_val, vin_val, cv1, cv2, self.sg_val, self.rho_val, self.g_val, self.n_val)

            if self.pred_x0:
                h1 = X0[0,i]
                h2 = X0[1,i]
            else:
                h1 = ca.DM([float(cv[i][0])])
                h2 = ca.DM([float(cv[i][0])])
            xk = ca.vertcat(h1, h2)
            
            n_i = cv[i].shape[0]
            for j in range(n_i-1):
                err = h2 - float(cv[i][j])
                J_data += ca.sumsqr(err)

                opts = {"abstol": 1e-6, "reltol": 1e-6, "max_num_steps": 200000}
                F = ca.integrator("F", "cvodes", self.ode, 0.0, time[i,j+1] - time[i,j], opts)
                sol = F(x0=xk, p=p_val)
                xk = sol["xf"]
                h2 = xk[1]

            J_data += ca.sumsqr(h2 - float(cv[i][-1]))

        lam = 1e-4
        J_reg = lam * (ca.sumsqr(cv1) + ca.sumsqr(cv2))

        opti.minimize(J_data + J_reg)

        opti.subject_to(opti.bounded(0, ca.vec(cv1), 1))
        opti.subject_to(opti.bounded(0, ca.vec(cv2), 1))

        if self.pred_x0:
            opti.subject_to(opti.bounded(0, ca.vec(X0), 8.5))

        p_opts = {
            "expand": True
        }

        s_opts = {
            "max_iter": 50000,
            "print_level": 0 if silent else 5,
            "tol": 1e-3,
            "hessian_approximation": "limited-memory"
        }

        opti.solver("ipopt", p_opts, s_opts)
        sol = opti.solve()

        cv1_hat = np.array(sol.value(cv1))
        cv2_hat = np.array(sol.value(cv2))

        if self.pred_x0:
            X0_hat = np.array(sol.value(X0))
            return cv1_hat, cv2_hat, X0_hat
        return cv1_hat, cv2_hat
    
    def step_pred(self, cv1, cv2, h1, h2, u, dt):
        """
        One-step prediction with variable dt using fast RK4-based discretization.
        """
        h1 = float(h1)
        h2 = float(h2)
        cv1 = float(cv1)
        cv2 = float(cv2)
        u = float(u)
        dt = float(dt)

        x0 = ca.DM([h1, h2])

        vin_val = MAX_F0*u
        p_val = ca.DM([self.a_val, vin_val, cv1, cv2, self.sg_val, self.rho_val, self.g_val, self.n_val])

        opts = {"abstol": 1e-8, "reltol": 1e-8, "max_num_steps": 50000}
        F = ca.integrator("F", "cvodes", self.ode, 0.0, dt, opts)
        sol = F(x0=x0, p=p_val)
        xk = sol["xf"]
        h2 = float(max(0.0, min(MAX_H, xk[1])))
        h1 = float(max(0.0, min(MAX_H, xk[0])))
        return h1, h2


class BlackBoxLinearDiscreteStateSpaceModel:
    def __init__(self, pred_x0: bool, state_dim: int = 10):
        self.pred_x0 = pred_x0
        self.state_dim = state_dim

    def multi_exp_param_estimation(self, cv, time, u, silent: bool = False):
        opti = ca.Opti()
        n_traj = cv.shape[0]

        # continuous-time parameters
        A = opti.variable(self.state_dim, self.state_dim)
        B = opti.variable(self.state_dim, 1)
        C = opti.variable(1, self.state_dim)
        D = opti.variable()

        if self.pred_x0:
            X0 = opti.variable(self.state_dim, n_traj)

        J_data = 0

        for i in range(n_traj):
            uk = float(u[i])

            if self.pred_x0:
                xk = X0[:, i]
            else:
                xk = ca.DM(np.ones(self.state_dim))

            n_i = cv[i].shape[0]

            for j in range(n_i):
                yk = C @ xk + D * uk
                err = yk - float(cv[i][j])
                J_data += ca.sumsqr(err)

                if j < n_i - 1:
                    dt_ij = float(time[i][j + 1] - time[i][j])
                    Ad_ij, Bd_ij = self._fourth_order_taylor_expansion(A, B, dt_ij)
                    xk = Ad_ij @ xk + Bd_ij * uk

        lam = 1e-4
        J_reg = lam * (
            ca.sumsqr(A) +
            ca.sumsqr(B) +
            ca.sumsqr(C) +
            ca.sumsqr(D)
        )

        opti.minimize(J_data + J_reg)

        opti.subject_to(opti.bounded(-2, ca.vec(A), 2))
        opti.subject_to(opti.bounded(-2, ca.vec(B), 2))
        opti.subject_to(opti.bounded(-2, ca.vec(C), 2))
        opti.subject_to(opti.bounded(-2, D, 2))

        if self.pred_x0:
            opti.subject_to(opti.bounded(0, ca.vec(X0), 8.5))

        p_opts = {
            "expand": True
        }

        s_opts = {
            "max_iter": 50000,
            "print_level": 0 if silent else 5,
            "tol": 1e-3
        }

        opti.solver("ipopt", p_opts, s_opts)
        sol = opti.solve()

        A_hat = np.array(sol.value(A))
        B_hat = np.array(sol.value(B))
        C_hat = np.array(sol.value(C))
        D_hat = np.array(sol.value(D))

        if self.pred_x0:
            X0_hat = np.array(sol.value(X0))
            return A_hat, B_hat, C_hat, D_hat, X0_hat
        return A_hat, B_hat, C_hat, D_hat
    
    def _fourth_order_taylor_expansion(self, A, B, dt):
        """
        Fast discrete-time matrices for one interval dt using Taylor-4 form.
        Works with CasADi symbolic variables and variable dt.
        """
        I = ca.DM.eye(self.state_dim)
        h = dt

        A2 = A @ A
        A3 = A2 @ A
        A4 = A3 @ A

        Ad = I + h*A + (h**2/2.0)*A2 + (h**3/6.0)*A3 + (h**4/24.0)*A4
        Bd = (h*I + (h**2/2.0)*A + (h**3/6.0)*A2 + (h**4/24.0)*A3 + (h**5/120.0)*A4) @ B

        return Ad, Bd
    
    def step_pred(self, A, B, C, D, xk, u, dt, return_discrete=False):
        """
        One-step prediction with variable dt using fast RK4-based discretization.
        """
        A = np.asarray(A, dtype=float).reshape(self.state_dim, self.state_dim)
        B = np.asarray(B, dtype=float).reshape(self.state_dim, 1)
        C = np.asarray(C, dtype=float).reshape(1, self.state_dim)
        xk = np.asarray(xk, dtype=float).reshape(self.state_dim, 1)
        D = float(np.asarray(D).squeeze())
        u = float(u)
        dt = float(dt)

        yk = C @ xk + D * u

        A2 = A @ A
        A3 = A2 @ A
        A4 = A3 @ A
        I = np.eye(self.state_dim)

        Ad = I + dt*A + (dt**2/2.0)*A2 + (dt**3/6.0)*A3 + (dt**4/24.0)*A4
        Bd = (dt*I + (dt**2/2.0)*A + (dt**3/6.0)*A2 + (dt**4/24.0)*A3 + (dt**5/120.0)*A4) @ B

        x_k1 = Ad @ xk + Bd * u

        if return_discrete:
            return x_k1, yk, Ad, Bd
        return x_k1, yk
    

class GreyBoxLinearDiscreteStateSpaceModel:
    def __init__(self, pred_x0: bool):
        self.pred_x0 = pred_x0

    def multi_exp_param_estimation(self, cv, time, u, silent: bool = False):
        opti = ca.Opti()
        n_traj = cv.shape[0]

        # declaring decision variables
        # free parameters only
        a11 = opti.variable()
        a21 = opti.variable()
        a22 = opti.variable()
        b1  = opti.variable()

        # known structure
        A = ca.vertcat(ca.horzcat(a11, 0), 
                       ca.horzcat(a21, a22))
        B = ca.vertcat(b1, 
                       0)
        C = ca.DM([[0, 1]])
        D = ca.DM([0])

        if self.pred_x0:
            X0 = opti.variable(2, n_traj)

        J_data = 0

        for i in range(n_traj):
            uk = float(u[i])

            if self.pred_x0:
                xk = X0[:, i]
            else:
                xk = ca.DM([[float(cv[i][0])],
                            [float(cv[i][0])]])

            n_i = cv[i].shape[0]

            for j in range(n_i):
                yk = C @ xk + D * uk
                err = yk - float(cv[i][j])
                J_data += ca.sumsqr(err)

                if j < n_i - 1:
                    dt_ij = float(time[i][j + 1] - time[i][j])
                    Ad_ij, Bd_ij = self._rk4_discretize(A, B, dt_ij)
                    xk = Ad_ij @ xk + Bd_ij * uk

        lam = 1e-4
        J_reg = lam * (
            ca.sumsqr(A) +
            ca.sumsqr(B)
        )

        opti.minimize(J_data + J_reg)

        opti.subject_to(opti.bounded(-2, ca.vec(A), 2))
        opti.subject_to(opti.bounded(-2, ca.vec(B), 2))

        if self.pred_x0:
            opti.subject_to(opti.bounded(0, ca.vec(X0), 8.5))

        p_opts = {
            "expand": True
        }

        s_opts = {
            "max_iter": 50000,
            "print_level": 0 if silent else 5,
            "tol": 1e-3
        }

        opti.solver("ipopt", p_opts, s_opts)
        sol = opti.solve()

        A_hat = np.array(sol.value(A))
        B_hat = np.array(sol.value(B))
        C_hat = np.array(sol.value(C))
        D_hat = np.array(sol.value(D))

        if self.pred_x0:
            X0_hat = np.array(sol.value(X0))
            return A_hat, B_hat, C_hat, D_hat, X0_hat
        return A_hat, B_hat, C_hat, D_hat
    
    def _rk4_discretize(self, A, B, dt):
        """
        Fast discrete-time matrices for one interval dt using RK4/Taylor-4 form.
        Works with CasADi symbolic variables and variable dt.
        """
        I = ca.DM.eye(2)
        h = dt

        A2 = A @ A
        A3 = A2 @ A
        A4 = A3 @ A

        Ad = I + h*A + (h**2/2.0)*A2 + (h**3/6.0)*A3 + (h**4/24.0)*A4
        Bd = (h*I + (h**2/2.0)*A + (h**3/6.0)*A2 + (h**4/24.0)*A3 + (h**5/120.0)*A4) @ B

        return Ad, Bd
    
    def step_pred(self, A, B, C, D, xk, u, dt, return_discrete=False):
        """
        One-step prediction with variable dt using fast RK4-based discretization.
        """
        A = np.asarray(A, dtype=float).reshape(2, 2)
        B = np.asarray(B, dtype=float).reshape(2, 1)
        C = np.asarray(C, dtype=float).reshape(1, 2)
        xk = np.asarray(xk, dtype=float).reshape(2, 1)
        D = float(np.asarray(D).squeeze())
        u = float(u)
        dt = float(dt)

        yk = C @ xk + D * u

        A2 = A @ A
        A3 = A2 @ A
        A4 = A3 @ A
        I = np.eye(2)

        Ad = I + dt*A + (dt**2/2.0)*A2 + (dt**3/6.0)*A3 + (dt**4/24.0)*A4
        Bd = (dt*I + (dt**2/2.0)*A + (dt**3/6.0)*A2 + (dt**4/24.0)*A3 + (dt**5/120.0)*A4) @ B

        x_k1 = Ad @ xk + Bd * u

        if return_discrete:
            return x_k1, yk, Ad, Bd
        return x_k1, yk