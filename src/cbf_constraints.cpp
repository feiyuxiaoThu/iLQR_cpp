#include "cbf_constraints.hpp"
#include <cmath>

namespace cbf {

double calculate_cbf_h(const Vector5d& ego_state, const Eigen::Vector3d& obs_state, double safe_dist) {
    double dx = ego_state(0) - obs_state(0);
    double dy = ego_state(1) - obs_state(1);
    double distance = std::hypot(dx, dy);
    double obs_radius = obs_state(2);
    return distance - obs_radius - safe_dist;
}

std::tuple<Vector5d, Matrix5d> calculate_cbf_h_derivatives(const Vector5d& ego_state, const Eigen::Vector3d& obs_state) {
    Vector5d gradient = Vector5d::Zero();
    Matrix5d hessian = Matrix5d::Zero();

    double dx = ego_state(0) - obs_state(0);
    double dy = ego_state(1) - obs_state(1);
    double distance_sq = dx * dx + dy * dy;
    double distance = std::sqrt(distance_sq);

    if (distance < 1e-6) {
        // Avoid division by zero if the vehicle is at the obstacle's center
        return std::make_tuple(gradient, hessian);
    }

    // Gradient dh/dx
    gradient(0) = dx / distance;
    gradient(1) = dy / distance;
    // gradient(2), gradient(3), gradient(4) are zero as h is not a direct function of v, theta, kappa

    // Hessian d²h/dx²
    double dist_cubed = distance_sq * distance;
    hessian(0, 0) = (dy * dy) / dist_cubed;
    hessian(0, 1) = -(dx * dy) / dist_cubed;
    hessian(1, 0) = -(dx * dy) / dist_cubed;
    hessian(1, 1) = (dx * dx) / dist_cubed;

    return std::make_tuple(gradient, hessian);
}


double calculate_acbf_h(const Vector5d& ego_state, const Eigen::Vector3d& obs_state, const Eigen::Vector2d& obs_velocity, double tau, double safe_dist) {
    // Ego velocity
    double v = ego_state(2);
    double theta = ego_state(3);
    Eigen::Vector2d ego_velocity(v * std::cos(theta), v * std::sin(theta));

    // Relative position and velocity
    Eigen::Vector2d rel_pos(obs_state(0) - ego_state(0), obs_state(1) - ego_state(1));
    Eigen::Vector2d rel_vel = obs_velocity - ego_velocity;

    // Predicted relative position
    Eigen::Vector2d pred_rel_pos = rel_pos + rel_vel * tau;

    // ACBF value
    double distance = pred_rel_pos.norm();
    double obs_radius = obs_state(2);
    return distance - obs_radius - safe_dist;
}

std::tuple<Vector5d, Matrix5d> calculate_acbf_h_derivatives(const Vector5d& ego_state, const Eigen::Vector3d& obs_state, const Eigen::Vector2d& obs_velocity, double tau, double safe_dist) {
    Vector5d gradient = Vector5d::Zero();
    Matrix5d hessian = Matrix5d::Zero();

    // State variables
    double x = ego_state(0);
    double y = ego_state(1);
    double v = ego_state(2);
    double theta = ego_state(3);
    double c = std::cos(theta);
    double s = std::sin(theta);

    // Ego velocity
    Eigen::Vector2d ego_velocity(v * c, v * s);

    // Relative position and velocity
    Eigen::Vector2d rel_pos(obs_state(0) - x, obs_state(1) - y);
    Eigen::Vector2d rel_vel = obs_velocity - ego_velocity;

    // Predicted relative position vector P
    Eigen::Vector2d P = rel_pos + rel_vel * tau;
    double Px = P(0);
    double Py = P(1);
    double P_norm = P.norm();

    if (P_norm < 1e-6) {
        return std::make_tuple(gradient, hessian);
    }

    // Jacobian of P (J_P) w.r.t state X = [x, y, v, theta, kappa]
    // dPx/dX, dPy/dX
    Vector5d dPx_dX, dPy_dX;
    dPx_dX << -1, 0, -c * tau, v * s * tau, 0;
    dPy_dX << 0, -1, -s * tau, -v * c * tau, 0;

    // Gradient of h = ||P|| - R_sum
    gradient = (Px * dPx_dX + Py * dPy_dX) / P_norm;

    // Hessians of Px and Py (H_Px, H_Py)
    Matrix5d H_Px = Matrix5d::Zero();
    H_Px(2, 3) = s * tau; H_Px(3, 2) = s * tau; // d/dv(dPx/dtheta) and d/dtheta(dPx/dv)
    H_Px(3, 3) = v * c * tau;                  // d/dtheta(dPx/dtheta)

    Matrix5d H_Py = Matrix5d::Zero();
    H_Py(2, 3) = -c * tau; H_Py(3, 2) = -c * tau; // d/dv(dPy/dtheta) and d/dtheta(dPy/dv)
    H_Py(3, 3) = v * s * tau;                   // d/dtheta(dPy/dtheta)

    // Hessian of h, using the formula: H_h = (1/||P||) * (J_P^T*J_P + Px*H_Px + Py*H_Py - grad*grad^T)
    Matrix5d JpT_Jp = dPx_dX * dPx_dX.transpose() + dPy_dX * dPy_dX.transpose();
    hessian = (JpT_Jp + Px * H_Px + Py * H_Py - gradient * gradient.transpose()) / P_norm;

    return std::make_tuple(gradient, hessian);
}


} // namespace cbf
