import numpy as np
import matplotlib.pyplot as plt

from scipy.integrate import trapezoid
from scipy.optimize import bisect
from scipy.special import eval_laguerre


# Параметры индивидуального задания

POTENTIAL_NUMBER = 16
N_EXCITED = 2

C_LENGTH = 0.5292
C_ENERGY = 27.212

L = 3.0 / C_LENGTH
V0 = 25.0 / C_ENERGY
W = 4.0

N = 6001
EPS = 1e-12
ENERGY_STEP = 0.002

X = np.linspace(-L, L, N)

H = X[1] - X[0]
C = H ** 2 / 12.0

R = N // 2

# Функция потенциальной энергии

def potential(x):
    x = np.asarray(x, dtype=float)

    return np.where(
        np.abs(x) < L,
        V0 * eval_laguerre(5, np.abs(x)),
        W
    )


U = potential(X)

# В крайних узлах волновая функция равна нулю.
# W используется для визуализации бесконечных стенок.


# Численное интегрирование методом трапеций

def integrate(y, x=X):
    return trapezoid(y, x=x)


# Метод Нумерова

def numerov(energy):
    q = 2.0 * (energy - U)
    f = C * q

    psi = np.zeros(N)
    phi = np.zeros(N)

    # Начальные условия на левой границе
    psi[0] = 0.0
    psi[1] = 1e-9

    # Начальные условия на правой границе
    phi[-1] = 0.0
    phi[-2] = 1e-9

    # Интегрирование слева направо
    for i in range(1, R + 2):
        psi[i + 1] = (
            2.0 * (1.0 - 5.0 * f[i]) * psi[i]
            - (1.0 + f[i - 1]) * psi[i - 1]
        ) / (1.0 + f[i + 1])

    # Интегрирование справа налево
    for i in range(N - 2, R - 2, -1):
        phi[i - 1] = (
            2.0 * (1.0 - 5.0 * f[i]) * phi[i]
            - (1.0 + f[i + 1]) * phi[i + 1]
        ) / (1.0 + f[i - 1])

    return psi, phi


# Пятиузловая формула первой производной

def derivative_at(values, i):
    return (
        values[i - 2]
        - 8.0 * values[i - 1]
        + 8.0 * values[i + 1]
        - values[i + 2]
    ) / (12.0 * H)


# Производная на всей координатной сетке

def derivative(values):
    result = np.gradient(
        values,
        H,
        edge_order=2
    )

    result[2:-2] = (
        values[:-4]
        - 8.0 * values[1:-3]
        + 8.0 * values[3:-1]
        - values[4:]
    ) / (12.0 * H)

    return result


# Функция согласования решений

def mismatch(energy, parity):
    psi, phi = numerov(energy)

    psi /= np.max(np.abs(psi))
    phi /= np.max(np.abs(phi))

    if parity == "even":
        # Для чётного состояния:
        # psi'(0) = 0

        d_left = derivative_at(psi, R)
        d_right = derivative_at(phi, R)

        return d_left - d_right

    if parity == "odd":
        # Для нечётного состояния:
        # psi(0) = 0

        return psi[R] + phi[R]

    raise ValueError("Неизвестный тип состояния")


# Нормировка волновой функции

def normalize(psi):
    norm = integrate(np.abs(psi) ** 2)

    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("Ошибка нормировки")

    psi = psi / np.sqrt(norm)

    if psi[1] < 0:
        psi = -psi

    return psi


# Сшивка левого и правого решений

def build_wavefunction(energy, parity):
    psi, phi = numerov(energy)

    psi /= np.max(np.abs(psi))
    phi /= np.max(np.abs(phi))

    if parity == "even":
        # Согласование значений функций в центре

        if abs(phi[R]) < EPS:
            raise ValueError("Ошибка сшивки")

        coefficient = psi[R] / phi[R]

    else:
        # В центре нечётная функция равна нулю,
        # поэтому согласовываем производные

        d_left = derivative_at(psi, R)
        d_right = derivative_at(phi, R)

        if abs(d_right) < EPS:
            raise ValueError("Ошибка сшивки")

        coefficient = d_left / d_right

    phi *= coefficient

    wave = np.zeros(N)

    wave[:R + 1] = psi[:R + 1]
    wave[R + 1:] = phi[R + 1:]

    # Устранение численной погрешности симметрии

    if parity == "even":
        wave = 0.5 * (wave + wave[::-1])
    else:
        wave = 0.5 * (wave - wave[::-1])
        wave[R] = 0.0

    wave[0] = 0.0
    wave[-1] = 0.0

    return normalize(wave)


# Подсчёт внутренних узлов волновой функции

def count_nodes(psi):
    values = psi[1:-1]

    threshold = 1e-8 * np.max(np.abs(values))

    values = values[
        np.abs(values) > threshold
    ]

    return int(
        np.count_nonzero(
            values[:-1] * values[1:] < 0
        )
    )


# Поиск собственных значений заданной чётности

def find_parity_levels(parity, required_count):
    levels = []

    e_min = float(np.min(U)) + 1e-6

    e_max = (
        float(np.max(U))
        + ((N_EXCITED + 2) * np.pi) ** 2
        / (8.0 * L ** 2)
        + 1.0
    )

    e_left = e_min
    f_left = mismatch(e_left, parity)

    while e_left < e_max:
        e_right = min(
            e_left + ENERGY_STEP,
            e_max
        )

        f_right = mismatch(
            e_right,
            parity
        )

        if f_left * f_right <= 0.0:
            energy = bisect(
                lambda e: mismatch(e, parity),
                e_left,
                e_right,
                xtol=EPS,
                maxiter=200
            )

            duplicate = any(
                abs(energy - level["energy"]) < 1e-9
                for level in levels
            )

            if not duplicate:
                psi = build_wavefunction(
                    energy,
                    parity
                )

                nodes = count_nodes(psi)

                expected_nodes = (
                    2 * len(levels)
                    + (1 if parity == "odd" else 0)
                )

                if nodes != expected_nodes:
                    raise RuntimeError(
                        "Пропущен энергетический уровень. "
                        "Уменьшите ENERGY_STEP."
                    )

                levels.append({
                    "energy": energy,
                    "psi": psi,
                    "nodes": nodes,
                    "parity": parity
                })

                print(
                    f"Найден уровень: "
                    f"E = {energy:.12f} Ха, "
                    f"узлов = {nodes}"
                )

                if len(levels) == required_count:
                    return levels

        e_left = e_right
        f_left = f_right

    raise RuntimeError(
        "Не удалось найти необходимое "
        "количество энергетических уровней"
    )


# Поиск основного и возбуждённых состояний

def find_energy_levels(n):
    even_count = n // 2 + 1
    odd_count = (n + 1) // 2

    levels = find_parity_levels(
        "even",
        even_count
    )

    if odd_count > 0:
        levels += find_parity_levels(
            "odd",
            odd_count
        )

    levels.sort(
        key=lambda state: state["energy"]
    )

    for i, state in enumerate(levels):
        if state["nodes"] != i:
            raise RuntimeError(
                "Нарушена осцилляционная теорема"
            )

        state["n"] = i

    return levels


# Квантовомеханические средние

def calculate_expectations(state):
    energy = state["energy"]
    psi = state["psi"]

    rho = np.abs(psi) ** 2

    dpsi = derivative(psi)

    # Проверка нормировки
    norm = integrate(rho)

    # Средняя координата
    mean_x = integrate(X * rho)

    # Средний квадрат координаты
    mean_x2 = integrate(X ** 2 * rho)

    # Среднее значение импульса
    mean_p = integrate(
        np.conjugate(psi) * (-1j * dpsi)
    )

    # Вторая производная из уравнения Шрёдингера
    d2psi = 2.0 * (U - energy) * psi

    # Средний квадрат импульса
    mean_p2 = np.real(
        integrate(
            np.conjugate(psi) * (-d2psi)
        )
    )

    # Дисперсия координаты
    delta_x2 = mean_x2 - mean_x ** 2

    # Дисперсия импульса
    delta_p2 = mean_p2 - abs(mean_p) ** 2

    # Средняя кинетическая энергия
    mean_t = mean_p2 / 2.0

    # Средняя потенциальная энергия
    mean_u = integrate(U * rho)

    # Независимая проверка кинетической энергии
    mean_t_check = 0.5 * integrate(
        np.abs(dpsi) ** 2
    )

    # Проверка полной энергии
    total_energy = mean_t + mean_u

    energy_error = abs(
        total_energy - energy
    )

    # Среднеквадратичные отклонения
    delta_x = np.sqrt(delta_x2)
    delta_p = np.sqrt(delta_p2)

    # Соотношение неопределённостей
    uncertainty = delta_x * delta_p

    # Вероятность обнаружения на [L/2, L]
    probability_mask = X >= L / 2.0 - EPS

    probability = integrate(
        rho[probability_mask],
        X[probability_mask]
    )

    return {
        "norm": norm,
        "mean_x": mean_x,
        "mean_x2": mean_x2,
        "mean_p": mean_p,
        "mean_p2": mean_p2,
        "delta_x2": delta_x2,
        "delta_p2": delta_p2,
        "delta_x": delta_x,
        "delta_p": delta_p,
        "mean_t": mean_t,
        "mean_u": mean_u,
        "mean_t_check": mean_t_check,
        "total_energy": total_energy,
        "energy_error": energy_error,
        "uncertainty": uncertainty,
        "probability": probability
    }


# Название квантового состояния

def state_name(n):
    if n == 0:
        return "Основное состояние"

    return f"Возбуждённое состояние n = {n}"


# Вывод результатов расчёта

def print_state_results(state):
    result = calculate_expectations(state)

    energy = state["energy"]
    n = state["n"]

    print("\n" + "=" * 64)
    print(state_name(n))
    print("=" * 64)

    print(
        f"Количество внутренних узлов: "
        f"{state['nodes']}"
    )

    print(
        f"Чётность: "
        f"{'чётная' if state['parity'] == 'even' else 'нечётная'}"
    )

    print("\nЭнергия:")

    print(f"E = {energy:.12f} Ха")
    print(f"E = {energy * C_ENERGY:.9f} эВ")

    print("\nНормировка:")

    print(
        f"Интеграл |ψ|² dx = "
        f"{result['norm']:.12f}"
    )

    print("\n1а. Средние значения координаты:")

    print(
        f"<x>   = "
        f"{result['mean_x']:.12e} а.е."
    )

    print(
        f"<x²>  = "
        f"{result['mean_x2']:.12f} а.е.²"
    )

    print(
        f"<x>   = "
        f"{result['mean_x'] * C_LENGTH:.12e} Å"
    )

    print(
        f"<x²>  = "
        f"{result['mean_x2'] * C_LENGTH ** 2:.12f} Å²"
    )

    print("\n1б. Средние значения импульса:")

    print(
        f"<px>  = "
        f"{result['mean_p'].real:.12e} "
        f"+ ({result['mean_p'].imag:.12e})i а.е."
    )

    print(
        f"<px²> = "
        f"{result['mean_p2']:.12f} а.е.²"
    )

    print("\n1в. Дисперсии координаты и импульса:")

    print(
        f"<(Δx)²>  = "
        f"{result['delta_x2']:.12f} а.е.²"
    )

    print(
        f"<(Δpx)²> = "
        f"{result['delta_p2']:.12f} а.е.²"
    )

    print(
        f"Δx = "
        f"{result['delta_x']:.12f} а.е."
    )

    print(
        f"Δpx = "
        f"{result['delta_p']:.12f} а.е."
    )

    print("\n1г. Средние значения энергии:")

    print(
        f"<T> = "
        f"{result['mean_t']:.12f} Ха"
    )

    print(
        f"<U> = "
        f"{result['mean_u']:.12f} Ха"
    )

    print(
        f"<T> = "
        f"{result['mean_t'] * C_ENERGY:.9f} эВ"
    )

    print(
        f"<U> = "
        f"{result['mean_u'] * C_ENERGY:.9f} эВ"
    )

    print("\n2. Вероятность обнаружения частицы:")

    print(
        f"P([L/2, L]) = "
        f"{result['probability']:.12f}"
    )

    print(
        f"P([L/2, L]) = "
        f"{result['probability'] * 100:.6f} %"
    )

    print("\nПроверка результатов:")

    print(
        f"<T> + <U> = "
        f"{result['total_energy']:.12f} Ха"
    )

    print(
        f"|E - <T> - <U>| = "
        f"{result['energy_error']:.12e}"
    )

    print(
        f"<T> через первую производную = "
        f"{result['mean_t_check']:.12f} Ха"
    )

    print(
        f"Δx * Δpx = "
        f"{result['uncertainty']:.12f}"
    )

    print("Теоретическая граница: Δx * Δpx >= 0.5")


# Настройка оформления графиков

def configure_plots():
    plt.style.use("default")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,

        "figure.figsize": (10, 5),
        "figure.facecolor": "#ffffff",

        "axes.facecolor": "#f8fafc",
        "axes.edgecolor": "#94a3b8",
        "axes.labelcolor": "#334155",
        "axes.titlecolor": "#1e293b",

        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,

        "axes.spines.top": False,
        "axes.spines.right": False,

        "grid.color": "#cbd5e1",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.65,

        "xtick.color": "#475569",
        "ytick.color": "#475569",

        "legend.frameon": False,

        "savefig.dpi": 300,
        "savefig.bbox": "tight"
    })


# Общая настройка координатных осей

def configure_axis(ax):
    ax.grid(True)

    ax.set_xlim(
        -L * C_LENGTH,
        L * C_LENGTH
    )

    ax.set_xlabel("Координата x, Å")

    ax.axhline(
        0,
        color="#64748b",
        linewidth=0.8
    )

    ax.axvline(
        0,
        color="#94a3b8",
        linewidth=0.8,
        linestyle=":"
    )


# График потенциальной энергии

def plot_potential(levels):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH
    u_ev = U * C_ENERGY

    ax.plot(
        x_angstrom[1:-1],
        u_ev[1:-1],
        color="#0f766e",
        linewidth=2.5,
        label=r"$U(x)=V_0 L_5(|x|)$"
    )

    ax.fill_between(
        x_angstrom[1:-1],
        u_ev[1:-1],
        0,
        color="#14b8a6",
        alpha=0.10
    )

    wall_top = 65.0

    wall_bottom = (
        V0 * eval_laguerre(5, L)
        * C_ENERGY
    )

    # Бесконечные стенки потенциальной ямы

    for boundary in [-L, L]:
        ax.vlines(
            boundary * C_LENGTH,
            wall_bottom,
            wall_top,
            color="#0f766e",
            linewidth=2.5
        )

        ax.annotate(
            "",
            xy=(
                boundary * C_LENGTH,
                wall_top + 5.0
            ),
            xytext=(
                boundary * C_LENGTH,
                wall_top - 5.0
            ),
            arrowprops={
                "arrowstyle": "->",
                "color": "#0f766e",
                "lw": 2.5
            }
        )

    # Энергетические уровни

    colors = [
        "#dc2626",
        "#64748b",
        "#7c3aed"
    ]

    for state in levels:
        n = state["n"]
        energy_ev = (
            state["energy"] * C_ENERGY
        )

        ax.axhline(
            energy_ev,
            color=colors[n % len(colors)],
            linestyle="--" if n != 1 else ":",
            linewidth=1.5,
            label=(
                f"E{n} = {energy_ev:.6f} эВ"
            )
        )

    configure_axis(ax)

    ax.set_xlim(-3.15, 3.15)

    ax.set_ylim(
        wall_bottom - 10.0,
        wall_top + 10.0
    )

    ax.set_ylabel("Потенциальная энергия, эВ")

    ax.set_title(
        "Потенциальная яма №16"
    )

    ax.legend(loc="lower center")

    fig.tight_layout()

    fig.savefig(
        "01_potential.png"
    )


# Графики волновых функций отдельных состояний

def plot_wavefunction(state):
    n = state["n"]

    x_angstrom = X * C_LENGTH

    # Перевод волновой функции
    # из а.е. длины в ангстремы

    psi = (
        state["psi"]
        / np.sqrt(C_LENGTH)
    )

    color = (
        "#2563eb"
        if n == 0
        else "#7c3aed"
    )

    fig, ax = plt.subplots()

    ax.plot(
        x_angstrom,
        psi,
        color=color,
        linewidth=2.3,
        label=rf"$\psi_{n}(x)$"
    )

    ax.fill_between(
        x_angstrom,
        psi,
        0,
        where=psi >= 0,
        interpolate=True,
        color=color,
        alpha=0.16
    )

    ax.fill_between(
        x_angstrom,
        psi,
        0,
        where=psi < 0,
        interpolate=True,
        color="#f97316",
        alpha=0.16
    )

    configure_axis(ax)

    ax.set_ylabel(
        r"$\psi(x)$, Å$^{-1/2}$"
    )

    ax.set_title(
        state_name(n)
        + ": волновая функция"
    )

    ax.legend(loc="upper center")

    fig.tight_layout()

    fig.savefig(
        f"02_wavefunction_n{n}.png"
    )


# Графики плотности вероятности

def plot_probability_density(state):
    n = state["n"]

    x_angstrom = X * C_LENGTH

    rho = (
        np.abs(state["psi"]) ** 2
        / C_LENGTH
    )

    result = calculate_expectations(state)

    fig, ax = plt.subplots()

    color = (
        "#0284c7"
        if n == 0
        else "#9333ea"
    )

    ax.plot(
        x_angstrom,
        rho,
        color=color,
        linewidth=2.3,
        label=rf"$|\psi_{n}(x)|^2$"
    )

    ax.fill_between(
        x_angstrom,
        rho,
        0,
        color=color,
        alpha=0.12
    )

    mask = x_angstrom >= 1.5 - EPS

    # Выделение интервала [L/2, L]

    ax.fill_between(
        x_angstrom[mask],
        rho[mask],
        0,
        color="#f59e0b",
        alpha=0.65,
        label=(
            f"P = "
            f"{result['probability'] * 100:.3f}%"
        )
    )

    ax.axvline(
        1.5,
        color="#d97706",
        linestyle="--",
        linewidth=1.3,
        label="x = L/2"
    )

    configure_axis(ax)

    ax.set_ylim(bottom=0)

    ax.set_ylabel(
        r"$|\psi(x)|^2$, Å$^{-1}$"
    )

    ax.set_title(
        state_name(n)
        + ": плотность вероятности"
    )

    ax.legend(loc="upper center")

    fig.tight_layout()

    fig.savefig(
        f"03_probability_n{n}.png"
    )


# Сравнение волновых функций

def plot_wavefunctions_comparison(states):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    colors = [
        "#2563eb",
        "#7c3aed"
    ]

    styles = [
        "-",
        "--"
    ]

    for i, state in enumerate(states):
        n = state["n"]

        psi = (
            state["psi"]
            / np.sqrt(C_LENGTH)
        )

        ax.plot(
            x_angstrom,
            psi,
            color=colors[i],
            linestyle=styles[i],
            linewidth=2.2,
            label=rf"$\psi_{n}(x)$"
        )

    configure_axis(ax)

    ax.set_ylabel(
        r"$\psi(x)$, Å$^{-1/2}$"
    )

    ax.set_title(
        "Сравнение волновых функций"
    )

    ax.legend(loc="upper center")

    fig.tight_layout()

    fig.savefig(
        "04_wavefunctions_comparison.png"
    )


# Сравнение плотностей вероятности

def plot_probabilities_comparison(states):
    fig, ax = plt.subplots()

    x_angstrom = X * C_LENGTH

    colors = [
        "#0284c7",
        "#9333ea"
    ]

    for i, state in enumerate(states):
        n = state["n"]

        rho = (
            np.abs(state["psi"]) ** 2
            / C_LENGTH
        )

        ax.plot(
            x_angstrom,
            rho,
            color=colors[i],
            linewidth=2.2,
            label=rf"$|\psi_{n}(x)|^2$"
        )

        ax.fill_between(
            x_angstrom,
            rho,
            0,
            color=colors[i],
            alpha=0.08
        )

    ax.axvspan(
        1.5,
        3.0,
        color="#f59e0b",
        alpha=0.13,
        label="[L/2, L]"
    )

    configure_axis(ax)

    ax.set_ylim(bottom=0)

    ax.set_ylabel(
        r"$|\psi(x)|^2$, Å$^{-1}$"
    )

    ax.set_title(
        "Сравнение плотностей вероятности"
    )

    ax.legend(loc="upper center")

    fig.tight_layout()

    fig.savefig(
        "05_probabilities_comparison.png"
    )


# Сохранение численных результатов в CSV

def save_results(states):
    header = (
        "n,"
        "energy_hartree,"
        "energy_ev,"
        "nodes,"
        "normalization,"
        "mean_x,"
        "mean_x2,"
        "mean_p,"
        "mean_p2,"
        "variance_x,"
        "variance_p,"
        "mean_t,"
        "mean_u,"
        "uncertainty,"
        "probability"
    )

    rows = []

    for state in states:
        result = calculate_expectations(state)

        rows.append([
            state["n"],
            state["energy"],
            state["energy"] * C_ENERGY,
            state["nodes"],
            result["norm"],
            result["mean_x"],
            result["mean_x2"],
            result["mean_p"].real,
            result["mean_p2"],
            result["delta_x2"],
            result["delta_p2"],
            result["mean_t"],
            result["mean_u"],
            result["uncertainty"],
            result["probability"]
        ])

    np.savetxt(
        "results.csv",
        np.array(rows),
        delimiter=",",
        header=header,
        comments="",
        fmt="%.12e"
    )


# Главная функция программы

def main():
    print("=" * 64)
    print("ЛАБОРАТОРНАЯ РАБОТА №1")
    print("Стационарное уравнение Шрёдингера")
    print("Метод пристрелки")
    print("=" * 64)

    print(
        f"\nНомер потенциала: "
        f"{POTENTIAL_NUMBER}"
    )

    print(
        f"Возбуждённое состояние: "
        f"n = {N_EXCITED}"
    )

    print("Индивидуальный вариант: 1б")

    print(f"\nV0 = {V0:.12f} Ха")
    print(f"L = {L:.12f} а.е.")

    print(f"N = {N}")
    print(f"h = {H:.12e} а.е.")

    print(
        f"Минимум потенциала на сетке: "
        f"{np.min(U):.9f} Ха"
    )

    print("\nПоиск собственных значений:\n")

    levels = find_energy_levels(
        N_EXCITED
    )

    print("\n" + "=" * 64)
    print("ЭНЕРГЕТИЧЕСКИЕ УРОВНИ")
    print("=" * 64)

    print(
        f"{'n':>3}"
        f"{'E, Ха':>21}"
        f"{'E, эВ':>21}"
        f"{'Узлы':>8}"
    )

    for state in levels:
        print(
            f"{state['n']:>3}"
            f"{state['energy']:>21.12f}"
            f"{state['energy'] * C_ENERGY:>21.9f}"
            f"{state['nodes']:>8}"
        )

    # Основное и второе возбуждённое состояния

    ground_state = levels[0]
    excited_state = levels[N_EXCITED]

    selected_states = [
        ground_state,
        excited_state
    ]

    # Вывод квантовомеханических средних

    for state in selected_states:
        print_state_results(state)

    # Проверка ортогональности состояний

    overlap = integrate(
        ground_state["psi"]
        * excited_state["psi"]
    )

    print("\n" + "=" * 64)
    print("Проверка ортогональности")

    print(
        f"<ψ0|ψ{N_EXCITED}> = "
        f"{overlap:.12e}"
    )

    # Построение графиков

    configure_plots()

    plot_potential(levels)

    for state in selected_states:
        plot_wavefunction(state)
        plot_probability_density(state)

    plot_wavefunctions_comparison(
        selected_states
    )

    plot_probabilities_comparison(
        selected_states
    )

    # Сохранение результатов

    save_results(selected_states)

    print("\nГрафики и результаты сохранены.")

    plt.show()


if __name__ == "__main__":
    main()