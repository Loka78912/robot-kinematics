import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="3D Симулятор Робота", layout="wide")
st.title("🦾 3D-симулятор кинематики трёхзвенного манипулятора")

# ==============================================================================
# БЛОК УЧАСТНИКА 1: Прямая кинематика и матрицы преобразования
# ==============================================================================
def get_rotation_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, -s, 0.0, 0.0],
        [s,  c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

def get_rotation_y(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [ c, 0.0, s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

def get_translation_x(L):
    return np.array([
        [1.0, 0.0, 0.0, L],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ])

def forward_kinematics(thetas, lengths):
    t1, t2, t3 = thetas
    L1, L2, L3 = lengths

    T0 = np.eye(4)
    p0 = T0[:3, 3]

    T_base_up = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, L1],
        [0.0, 0.0, 0.0, 1.0]
    ])
    T1 = T0 @ get_rotation_z(t1) @ T_base_up
    p1 = T1[:3, 3]

    T2 = T1 @ get_rotation_y(t2) @ get_translation_x(L2)
    p2 = T2[:3, 3]

    T3 = T2 @ get_rotation_y(t3) @ get_translation_x(L3)
    p3 = T3[:3, 3]

    return np.array([p0, p1, p2, p3])

# ==============================================================================
# БЛОК УЧАСТНИКА 2: Обратная кинематика и метод Якоби
# ==============================================================================
def compute_jacobian(thetas, lengths, eps=1e-5):
    J = np.zeros((3, 3))
    current_pos = forward_kinematics(thetas, lengths)[-1]

    for i in range(3):
        thetas_step = np.copy(thetas)
        thetas_step[i] += eps
        new_pos = forward_kinematics(thetas_step, lengths)[-1]
        J[:, i] = (new_pos - current_pos) / eps
    return J

def inverse_kinematics(target, lengths, initial_thetas=None, max_iter=150, tol=1e-3):
    if initial_thetas is None:
        thetas = np.array([0.1, -0.5, 0.5])
    else:
        thetas = np.copy(initial_thetas)

    for _ in range(max_iter):
        current_pos = forward_kinematics(thetas, lengths)[-1]
        error = target - current_pos

        if np.linalg.norm(error) < tol:
            break

        J = compute_jacobian(thetas, lengths)
        J_inv = np.linalg.pinv(J)
        thetas += 0.5 * (J_inv @ error)

    # Нормализация углов в диапазон [-pi; pi], чтобы не было оборотов > 360°
    thetas = (thetas + np.pi) % (2 * np.pi) - np.pi
    return thetas

# ==============================================================================
# БЛОК УЧАСТНИКА 3: Рабочая зона, плавная траектория и скорости
# ==============================================================================
def check_reachability(target, lengths):
    L1, L2, L3 = lengths
    shoulder_pos = np.array([0.0, 0.0, L1])
    dist_from_shoulder = np.linalg.norm(target - shoulder_pos)

    r_max = L2 + L3
    r_min = abs(L2 - L3)
    volume = (4/3) * np.pi * (r_max**3 - r_min**3)

    is_ok = (r_min <= dist_from_shoulder <= r_max)
    return is_ok, dist_from_shoulder, r_min, r_max, volume

def smooth_trajectory(theta_start, theta_end, t_norm):
    """Полином 5-й степени: s(t) = 10t^3 - 15t^4 + 6t^5"""
    s = 10 * (t_norm**3) - 15 * (t_norm**4) + 6 * (t_norm**5)
    return theta_start + s * (theta_end - theta_start)

def smooth_velocity(theta_start, theta_end, t_norm):
    """Первая производная полинома 5-й степени: s'(t) = 30t^2 - 60t^3 + 30t^4"""
    ds_dt = 30 * (t_norm**2) - 60 * (t_norm**3) + 30 * (t_norm**4)
    return ds_dt * (theta_end - theta_start)

# ==============================================================================
# ИНТЕРФЕЙС И ВИЗУАЛИЗАЦИЯ
# ==============================================================================
st.sidebar.header("⚙️ Параметры робота")
L1 = st.sidebar.slider("Высота базы L1 (см)", 2.0, 10.0, 5.0)
L2 = st.sidebar.slider("Длина плеча L2 (см)", 4.0, 15.0, 8.0)
L3 = st.sidebar.slider("Длина предплечья L3 (см)", 3.0, 12.0, 6.0)
lengths = [L1, L2, L3]

st.sidebar.header("🎯 Координаты цели")
tx = st.sidebar.slider("Цель X", -15.0, 15.0, 7.0)
ty = st.sidebar.slider("Цель Y", -15.0, 15.0, 5.0)
tz = st.sidebar.slider("Цель Z", 0.0, 20.0, 8.0)
target = np.array([tx, ty, tz])

st.sidebar.header("⏱️ Симуляция движения")
t_progress = st.sidebar.slider("Прогресс движения (t)", 0.0, 1.0, 1.0, step=0.05)

is_ok, dist, r_min, r_max, workspace_vol = check_reachability(target, lengths)

start_angles = np.array([0.0, -np.pi/3, np.pi/3])
target_angles = inverse_kinematics(target, lengths)
current_angles = smooth_trajectory(start_angles, target_angles, t_progress)

points = forward_kinematics(current_angles, lengths)
end_effector = points[-1]

# --- ВЕРХНИЙ БЛОК: 3D-модель и цифры ---
col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("📊 Расчётные данные")
    if is_ok:
        st.success("✅ Цель в рабочей зоне!")
    else:
        st.error(f"❌ Цель вне зоны! Радиус от плеча: [{r_min:.1f}; {r_max:.1f}] см")

    st.metric("Объём рабочей зоны", f"{workspace_vol:.1f} см³")
    st.write("**Углы суставов (в градусах):**")
    deg = np.degrees(current_angles)
    st.write(f"- Поворот базы ($\\theta_1$): `{deg[0]:.1f}°`")
    st.write(f"- Наклон плеча ($\\theta_2$): `{deg[1]:.1f}°`")
    st.write(f"- Наклон локтя ($\\theta_3$): `{deg[2]:.1f}°`")

    error_dist = np.linalg.norm(target - end_effector)
    st.write(f"**Текущее расстояние до цели:** `{error_dist:.2f} см`")

with col1:
    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=points[:, 0], y=points[:, 1], z=points[:, 2],
        mode='lines+markers',
        name='Манипулятор',
        line=dict(color='#1f77b4', width=10),
        marker=dict(size=6, color=['black', 'orange', 'orange', 'red'])
    ))

    fig.add_trace(go.Scatter3d(
        x=[tx], y=[ty], z=[tz],
        mode='markers',
        name='Цель',
        marker=dict(size=10, color='green' if is_ok else 'crimson', symbol='diamond')
    ))

    u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
    xs = r_max * np.cos(u) * np.sin(v)
    ys = r_max * np.sin(u) * np.sin(v)
    zs = r_max * np.cos(v) + L1
    fig.add_trace(go.Surface(
        x=xs, y=ys, z=zs,
        opacity=0.1, showscale=False, name='Граница зоны',
        colorscale=[[0, 'cyan'], [1, 'cyan']]
    ))

    max_range = L1 + L2 + L3
    fig.update_layout(
        scene=dict(
            xaxis=dict(range=[-max_range, max_range], title='X (см)'),
            yaxis=dict(range=[-max_range, max_range], title='Y (см)'),
            zaxis=dict(range=[0, max_range + 2], title='Z (см)'),
            aspectmode='cube'
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

# --- НИЖНИЙ БЛОК: Графики плавности движения (Участник 3) ---
st.divider()
st.subheader("📈 Анализ плавности траектории (полиномиальная интерполяция 5-й степени)")

t_grid = np.linspace(0, 1, 100)
angles_history = np.array([np.degrees(smooth_trajectory(start_angles, target_angles, t)) for t in t_grid])
vel_history = np.array([np.degrees(smooth_velocity(start_angles, target_angles, t)) for t in t_grid])

g_col1, g_col2 = st.columns(2)
joint_names = ['База (θ₁)', 'Плечо (θ₂)', 'Локоть (θ₃)']
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']

with g_col1:
    fig_ang = go.Figure()
    for i in range(3):
        fig_ang.add_trace(go.Scatter(x=t_grid, y=angles_history[:, i], mode='lines', name=joint_names[i], line=dict(color=colors[i], width=3)))
    # Вертикальная линия текущего времени t
    fig_ang.add_vline(x=t_progress, line_dash="dash", line_color="red", annotation_text="Текущий момент t")
    fig_ang.update_layout(title="Изменение углов суставов θ(t)", xaxis_title="Время t (норм.)", yaxis_title="Угол (градусы)", height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_ang, use_container_width=True)

with g_col2:
    fig_vel = go.Figure()
    for i in range(3):
        fig_vel.add_trace(go.Scatter(x=t_grid, y=vel_history[:, i], mode='lines', name=joint_names[i], line=dict(color=colors[i], width=3)))
    fig_vel.add_vline(x=t_progress, line_dash="dash", line_color="red", annotation_text="Текущий момент t")
    fig_vel.update_layout(title="Угловая скорость суставов ω(t) = θ'(t)", xaxis_title="Время t (норм.)", yaxis_title="Скорость (град/с)", height=320, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_vel, use_container_width=True)
