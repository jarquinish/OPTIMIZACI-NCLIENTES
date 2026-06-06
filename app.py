
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from scipy.optimize import minimize
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, timedelta
from io import BytesIO

# ============================================================
# Modelo de Frontera Eficiente de Portafolios
# Aplicación educativa basada en Markowitz
# ============================================================

st.set_page_config(
    page_title="Frontera Eficiente de Portafolios",
    page_icon="📈",
    layout="wide"
)


def get_asset_presets():
    """Devuelve presets de activos para facilitar la selección inicial."""
    return {
        "Tecnología USA": ["AAPL", "MSFT", "NVDA", "GOOGL", "META"],
        "Índices / ETFs USA": ["SPY", "QQQ", "DIA", "IWM"],
        "Portafolio balanceado": ["SPY", "TLT", "GLD", "VNQ"],
        "México / ETFs": ["EWW", "NAFTRACISHRS.MX", "CETETRC.MX"],
        "Cripto referencial": ["BTC-USD", "ETH-USD"],
        "Defensivo global": ["SPY", "TLT", "GLD", "XLU", "XLP"],
        "Personalizado": []
    }


def parse_tickers(ticker_input):
    """Convierte texto separado por comas en una lista limpia de tickers únicos."""
    if not ticker_input:
        return []
    tickers = [
        ticker.strip().upper()
        for ticker in ticker_input.split(",")
        if ticker.strip()
    ]
    return list(dict.fromkeys(tickers))


@st.cache_data(show_spinner=False)
def download_data(tickers, start_date, end_date):
    """Descarga precios ajustados desde Yahoo Finance."""
    data = yf.download(
        tickers=tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

    if data.empty:
        return pd.DataFrame(), tickers

    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            prices = data["Close"].copy()
        else:
            prices = data.xs("Close", axis=1, level=1, drop_level=True).copy()
    else:
        prices = data[["Close"]].copy()
        prices.columns = tickers[:1]

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])

    prices = prices.dropna(axis=1, how="all")
    valid_threshold = max(30, int(len(prices) * 0.70))
    valid_cols = [col for col in prices.columns if prices[col].dropna().shape[0] >= valid_threshold]
    discarded = [ticker for ticker in tickers if ticker not in valid_cols]

    prices = prices[valid_cols].ffill().dropna()

    return prices, discarded


def calculate_returns(prices):
    """Calcula rendimientos diarios."""
    return prices.pct_change().dropna()


def portfolio_return(weights, mean_returns):
    """Rentabilidad anual esperada del portafolio."""
    return float(np.dot(weights, mean_returns))


def portfolio_variance(weights, cov_matrix):
    """Varianza anual del portafolio."""
    return float(np.dot(weights.T, np.dot(cov_matrix, weights)))


def portfolio_volatility(weights, cov_matrix):
    """Volatilidad anual del portafolio."""
    variance = portfolio_variance(weights, cov_matrix)
    return float(np.sqrt(max(variance, 0)))


def portfolio_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    """Sharpe Ratio del portafolio."""
    vol = portfolio_volatility(weights, cov_matrix)
    if vol <= 0:
        return np.nan
    return float((portfolio_return(weights, mean_returns) - risk_free_rate) / vol)


def negative_sharpe(weights, mean_returns, cov_matrix, risk_free_rate):
    """Función objetivo negativa para maximizar Sharpe vía minimize."""
    sharpe = portfolio_sharpe(weights, mean_returns, cov_matrix, risk_free_rate)
    if np.isnan(sharpe):
        return 1e9
    return -sharpe


def simulate_portfolios(num_portfolios, mean_returns, cov_matrix, risk_free_rate):
    """Simula portafolios aleatorios normalizando sus pesos a 1."""
    num_assets = len(mean_returns)
    records = []

    for _ in range(num_portfolios):
        weights = np.random.random(num_assets)
        weights = weights / np.sum(weights)

        ret = portfolio_return(weights, mean_returns)
        vol = portfolio_volatility(weights, cov_matrix)
        sharpe = (ret - risk_free_rate) / vol if vol > 0 else np.nan

        row = {
            "Rentabilidad": ret,
            "Volatilidad": vol,
            "Sharpe": sharpe
        }

        for asset, weight in zip(mean_returns.index, weights):
            row[f"Peso_{asset}"] = weight

        records.append(row)

    return pd.DataFrame(records)


def optimize_max_sharpe(mean_returns, cov_matrix, risk_free_rate):
    """Optimiza el portafolio con mayor Sharpe Ratio."""
    num_assets = len(mean_returns)
    initial_guess = np.array([1 / num_assets] * num_assets)
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = (
        {"type": "eq", "fun": lambda x: np.sum(x) - 1},
    )

    return minimize(
        negative_sharpe,
        initial_guess,
        args=(mean_returns, cov_matrix, risk_free_rate),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )


def optimize_min_volatility(mean_returns, cov_matrix):
    """Optimiza el portafolio con mínima volatilidad."""
    num_assets = len(mean_returns)
    initial_guess = np.array([1 / num_assets] * num_assets)
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = (
        {"type": "eq", "fun": lambda x: np.sum(x) - 1},
    )

    return minimize(
        portfolio_volatility,
        initial_guess,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )


def optimize_target_return(mean_returns, cov_matrix, target_return):
    """Minimiza volatilidad sujeto a una rentabilidad objetivo."""
    num_assets = len(mean_returns)
    initial_guess = np.array([1 / num_assets] * num_assets)
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = (
        {"type": "eq", "fun": lambda x: np.sum(x) - 1},
        {"type": "eq", "fun": lambda x: portfolio_return(x, mean_returns) - target_return}
    )

    return minimize(
        portfolio_volatility,
        initial_guess,
        args=(cov_matrix,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )


def optimize_target_volatility(mean_returns, cov_matrix, target_volatility):
    """Maximiza rentabilidad sujeto a una volatilidad objetivo."""
    num_assets = len(mean_returns)
    initial_guess = np.array([1 / num_assets] * num_assets)
    bounds = tuple((0, 1) for _ in range(num_assets))
    constraints = (
        {"type": "eq", "fun": lambda x: np.sum(x) - 1},
        {"type": "eq", "fun": lambda x: portfolio_volatility(x, cov_matrix) - target_volatility}
    )

    return minimize(
        lambda weights: -portfolio_return(weights, mean_returns),
        initial_guess,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )


def calculate_drawdown(portfolio_returns):
    """Calcula drawdown máximo a partir de rendimientos diarios."""
    cumulative = (1 + portfolio_returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return float(drawdown.min())


def calculate_effective_diversification(weights):
    """Calcula número efectivo de activos usando inverso de HHI."""
    weights = np.array(weights)
    hhi = np.sum(weights ** 2)
    if hhi <= 0:
        return np.nan
    return float(1 / hhi)


def calculate_asset_metrics(returns, mean_returns, weights, risk_free_rate):
    """Calcula indicadores individuales por activo."""
    asset_vol = returns.std() * np.sqrt(252)
    asset_sharpe = (mean_returns - risk_free_rate) / asset_vol.replace(0, np.nan)
    contribution_return = weights * mean_returns.values

    return pd.DataFrame({
        "Activo": mean_returns.index,
        "Rentabilidad anual": mean_returns.values,
        "Volatilidad anual": asset_vol.values,
        "Sharpe individual": asset_sharpe.values,
        "Peso recomendado": weights,
        "Contribución al rendimiento": contribution_return
    })


def get_portfolio_metrics(weights, mean_returns, cov_matrix, returns, risk_free_rate):
    """Consolida métricas del portafolio seleccionado."""
    port_daily_returns = returns.dot(weights)

    return {
        "Rentabilidad anual esperada": portfolio_return(weights, mean_returns),
        "Volatilidad anual esperada": portfolio_volatility(weights, cov_matrix),
        "Sharpe Ratio": portfolio_sharpe(weights, mean_returns, cov_matrix, risk_free_rate),
        "Varianza": portfolio_variance(weights, cov_matrix),
        "Drawdown máximo": calculate_drawdown(port_daily_returns),
        "Peso máximo en un activo": float(np.max(weights)),
        "Diversificación efectiva": calculate_effective_diversification(weights)
    }


def concentration_label(max_weight, effective_div, num_assets):
    """Etiqueta simple de concentración del portafolio."""
    if max_weight >= 0.50:
        return "altamente concentrado"
    if effective_div < max(2, num_assets * 0.40):
        return "moderadamente concentrado"
    return "bien diversificado"


def create_efficient_frontier_chart(results_df, selected_portfolio, max_sharpe_portfolio, min_vol_portfolio):
    """Crea gráfica interactiva de frontera eficiente."""
    fig = px.scatter(
        results_df,
        x="Volatilidad",
        y="Rentabilidad",
        color="Sharpe",
        color_continuous_scale="Viridis",
        title="Frontera eficiente simulada",
        labels={
            "Volatilidad": "Volatilidad anualizada",
            "Rentabilidad": "Rentabilidad anualizada",
            "Sharpe": "Sharpe Ratio"
        },
        hover_data={
            "Volatilidad": ":.2%",
            "Rentabilidad": ":.2%",
            "Sharpe": ":.2f"
        }
    )

    fig.add_trace(go.Scatter(
        x=[max_sharpe_portfolio["Volatilidad"]],
        y=[max_sharpe_portfolio["Rentabilidad"]],
        mode="markers",
        marker=dict(size=16, symbol="star"),
        name="Máximo Sharpe"
    ))

    fig.add_trace(go.Scatter(
        x=[min_vol_portfolio["Volatilidad"]],
        y=[min_vol_portfolio["Rentabilidad"]],
        mode="markers",
        marker=dict(size=16, symbol="diamond"),
        name="Mínima volatilidad"
    ))

    fig.add_trace(go.Scatter(
        x=[selected_portfolio["Volatilidad"]],
        y=[selected_portfolio["Rentabilidad"]],
        mode="markers",
        marker=dict(size=18, symbol="x"),
        name="Portafolio seleccionado"
    ))

    fig.update_layout(
        template="plotly_white",
        height=620,
        legend_title_text="Portafolios destacados",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%"
    )

    return fig


def create_weights_chart(weights, tickers):
    """Crea gráfica de barras de distribución de pesos."""
    weights_df = pd.DataFrame({
        "Activo": tickers,
        "Peso": weights
    }).sort_values("Peso", ascending=False)

    fig = px.bar(
        weights_df,
        x="Activo",
        y="Peso",
        title="Distribución recomendada del portafolio",
        text=weights_df["Peso"].map(lambda x: f"{x:.1%}")
    )

    fig.update_layout(
        template="plotly_white",
        yaxis_tickformat=".0%",
        height=430
    )
    fig.update_traces(textposition="outside")

    return fig


def create_correlation_heatmap(returns):
    """Crea heatmap de correlación entre activos."""
    corr = returns.corr()

    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Matriz de correlación entre activos",
        zmin=-1,
        zmax=1
    )

    fig.update_layout(
        template="plotly_white",
        height=560
    )

    return fig


def to_excel_bytes(sheets):
    """Genera un archivo Excel en memoria con múltiples hojas."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    output.seek(0)
    return output.getvalue()


def format_percent_df(df, percent_cols):
    """Formatea columnas seleccionadas como porcentaje para visualización."""
    out = df.copy()
    for col in percent_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda x: f"{x:.2%}" if pd.notnull(x) else "")
    return out


def main():
    st.title("Modelo de Frontera Eficiente de Portafolios")
    st.subheader("Optimización de mezcla de activos según rentabilidad o volatilidad objetivo")

    st.warning(
        "Este modelo es únicamente informativo y educativo. "
        "No constituye asesoría financiera personalizada ni recomendación de inversión."
    )

    st.markdown(
        """
        Esta herramienta utiliza el modelo de Markowitz para estimar combinaciones óptimas de activos
        con base en rentabilidad esperada, volatilidad, correlación y rendimiento ajustado por riesgo.
        """
    )

    presets = get_asset_presets()

    with st.sidebar:
        st.header("Parámetros del análisis")

        preset_name = st.selectbox(
            "Selecciona un preset de activos",
            list(presets.keys())
        )

        preset_tickers = presets[preset_name]

        manual_input = st.text_input(
            "Tickers manuales separados por coma",
            value=", ".join(preset_tickers) if preset_tickers else "AAPL, MSFT, NVDA, GOOGL, META"
        )

        combine_preset = st.checkbox(
            "Combinar preset con tickers manuales",
            value=False,
            help="Si está activo, se unirán los tickers del preset con los ingresados manualmente."
        )

        start_date = st.date_input(
            "Fecha inicial",
            value=date.today() - timedelta(days=365 * 5)
        )

        end_date = st.date_input(
            "Fecha final",
            value=date.today()
        )

        risk_free_rate_pct = st.number_input(
            "Tasa libre de riesgo anual (%)",
            min_value=0.0,
            max_value=50.0,
            value=4.0,
            step=0.25
        )

        num_portfolios = st.slider(
            "Número de portafolios simulados",
            min_value=1000,
            max_value=50000,
            value=10000,
            step=1000
        )

        optimization_mode = st.selectbox(
            "Modo de optimización",
            [
                "Maximizar Sharpe Ratio",
                "Minimizar volatilidad",
                "Alcanzar rentabilidad objetivo",
                "Alcanzar volatilidad objetivo"
            ]
        )

        target_return_pct = None
        target_volatility_pct = None

        if optimization_mode == "Alcanzar rentabilidad objetivo":
            target_return_pct = st.number_input(
                "Rentabilidad objetivo anual (%)",
                min_value=-50.0,
                max_value=200.0,
                value=15.0,
                step=0.5
            )

        if optimization_mode == "Alcanzar volatilidad objetivo":
            target_volatility_pct = st.number_input(
                "Volatilidad objetivo anual (%)",
                min_value=0.1,
                max_value=200.0,
                value=20.0,
                step=0.5
            )

        run_analysis = st.button("Ejecutar análisis", type="primary")

    if not run_analysis:
        st.info("Configura los parámetros en la barra lateral y presiona **Ejecutar análisis**.")
        return

    manual_tickers = parse_tickers(manual_input)

    if combine_preset and preset_name != "Personalizado":
        tickers = list(dict.fromkeys(preset_tickers + manual_tickers))
    else:
        tickers = manual_tickers

    if len(tickers) < 2:
        st.error("Debes seleccionar al menos 2 activos para construir un portafolio.")
        return

    if start_date >= end_date:
        st.error("La fecha inicial debe ser anterior a la fecha final.")
        return

    risk_free_rate = risk_free_rate_pct / 100

    with st.spinner("Descargando precios históricos y calculando indicadores..."):
        try:
            prices, discarded = download_data(tickers, start_date, end_date)
        except Exception as exc:
            st.error(f"No fue posible descargar los datos históricos. Detalle: {exc}")
            return

    if discarded:
        st.warning(
            "Estos activos fueron descartados por falta de datos suficientes: "
            + ", ".join(discarded)
        )

    if prices.empty or prices.shape[1] < 2:
        st.error("No hay suficientes activos válidos con datos históricos para optimizar.")
        return

    returns = calculate_returns(prices)

    if returns.empty or returns.shape[0] < 30:
        st.error("No hay suficientes observaciones históricas para calcular rendimientos confiables.")
        return

    assets = list(returns.columns)
    mean_returns = returns.mean() * 252
    cov_matrix = returns.cov() * 252

    st.success(f"Análisis ejecutado con {len(assets)} activos válidos: {', '.join(assets)}")

    min_possible_return = float(mean_returns.min())
    max_possible_return = float(mean_returns.max())

    min_vol_result = optimize_min_volatility(mean_returns, cov_matrix)
    max_sharpe_result = optimize_max_sharpe(mean_returns, cov_matrix, risk_free_rate)

    if not min_vol_result.success:
        st.error("La optimización de mínima volatilidad no convergió correctamente.")
        return

    if not max_sharpe_result.success:
        st.error("La optimización de máximo Sharpe no convergió correctamente.")
        return

    min_vol_weights = min_vol_result.x
    max_sharpe_weights = max_sharpe_result.x

    min_vol_metrics = get_portfolio_metrics(
        min_vol_weights, mean_returns, cov_matrix, returns, risk_free_rate
    )
    max_sharpe_metrics = get_portfolio_metrics(
        max_sharpe_weights, mean_returns, cov_matrix, returns, risk_free_rate
    )

    if optimization_mode == "Maximizar Sharpe Ratio":
        selected_weights = max_sharpe_weights
        selected_label = "Máximo Sharpe Ratio"

    elif optimization_mode == "Minimizar volatilidad":
        selected_weights = min_vol_weights
        selected_label = "Mínima volatilidad"

    elif optimization_mode == "Alcanzar rentabilidad objetivo":
        target_return = target_return_pct / 100

        if target_return < min_possible_return - 1e-6 or target_return > max_possible_return + 1e-6:
            st.error(
                f"La rentabilidad objetivo no parece factible con estos activos. "
                f"Rango aproximado disponible: {min_possible_return:.2%} a {max_possible_return:.2%}."
            )
            return

        selected_result = optimize_target_return(mean_returns, cov_matrix, target_return)

        if not selected_result.success:
            st.error(
                "No fue posible encontrar una mezcla que alcance la rentabilidad objetivo. "
                "Prueba con otro objetivo o con otros activos."
            )
            return

        selected_weights = selected_result.x
        selected_label = f"Rentabilidad objetivo: {target_return:.2%}"

    else:
        target_volatility = target_volatility_pct / 100

        min_feasible_vol = min_vol_metrics["Volatilidad anual esperada"]
        max_individual_vol = float((returns.std() * np.sqrt(252)).max())

        if target_volatility < min_feasible_vol - 1e-6 or target_volatility > max_individual_vol + 1e-6:
            st.error(
                f"La volatilidad objetivo no parece factible con estos activos. "
                f"Rango aproximado disponible: {min_feasible_vol:.2%} a {max_individual_vol:.2%}."
            )
            return

        selected_result = optimize_target_volatility(mean_returns, cov_matrix, target_volatility)

        if not selected_result.success:
            st.error(
                "No fue posible encontrar una mezcla que alcance la volatilidad objetivo. "
                "Prueba con otro objetivo o con otros activos."
            )
            return

        selected_weights = selected_result.x
        selected_label = f"Volatilidad objetivo: {target_volatility:.2%}"

    selected_metrics = get_portfolio_metrics(
        selected_weights, mean_returns, cov_matrix, returns, risk_free_rate
    )

    with st.spinner("Simulando portafolios aleatorios..."):
        results_df = simulate_portfolios(
            num_portfolios,
            mean_returns,
            cov_matrix,
            risk_free_rate
        )

    selected_portfolio = {
        "Rentabilidad": selected_metrics["Rentabilidad anual esperada"],
        "Volatilidad": selected_metrics["Volatilidad anual esperada"],
        "Sharpe": selected_metrics["Sharpe Ratio"]
    }

    max_sharpe_portfolio = {
        "Rentabilidad": max_sharpe_metrics["Rentabilidad anual esperada"],
        "Volatilidad": max_sharpe_metrics["Volatilidad anual esperada"],
        "Sharpe": max_sharpe_metrics["Sharpe Ratio"]
    }

    min_vol_portfolio = {
        "Rentabilidad": min_vol_metrics["Rentabilidad anual esperada"],
        "Volatilidad": min_vol_metrics["Volatilidad anual esperada"],
        "Sharpe": min_vol_metrics["Sharpe Ratio"]
    }

    concentration = concentration_label(
        selected_metrics["Peso máximo en un activo"],
        selected_metrics["Diversificación efectiva"],
        len(assets)
    )

    st.divider()
    st.header("Resumen ejecutivo")

    st.markdown(
        f"""
        El portafolio óptimo bajo el criterio **{selected_label}** tiene una rentabilidad esperada anual de
        **{selected_metrics["Rentabilidad anual esperada"]:.2%}**, una volatilidad anual de
        **{selected_metrics["Volatilidad anual esperada"]:.2%}** y un Sharpe Ratio de
        **{selected_metrics["Sharpe Ratio"]:.2f}**.

        De acuerdo con la distribución de pesos, el portafolio está **{concentration}**.
        """
    )

    metric_cols = st.columns(6)
    metric_cols[0].metric("Rentabilidad anual", f"{selected_metrics['Rentabilidad anual esperada']:.2%}")
    metric_cols[1].metric("Volatilidad anual", f"{selected_metrics['Volatilidad anual esperada']:.2%}")
    metric_cols[2].metric("Sharpe Ratio", f"{selected_metrics['Sharpe Ratio']:.2f}")
    metric_cols[3].metric("Drawdown máximo", f"{selected_metrics['Drawdown máximo']:.2%}")
    metric_cols[4].metric("Peso máximo", f"{selected_metrics['Peso máximo en un activo']:.2%}")
    metric_cols[5].metric("Diversificación efectiva", f"{selected_metrics['Diversificación efectiva']:.2f}")

    st.divider()
    st.header("Frontera eficiente")

    frontier_fig = create_efficient_frontier_chart(
        results_df,
        selected_portfolio,
        max_sharpe_portfolio,
        min_vol_portfolio
    )
    st.plotly_chart(frontier_fig, use_container_width=True)

    st.divider()
    st.header("Asignación recomendada")

    weights_df = pd.DataFrame({
        "Activo": assets,
        "Peso recomendado": selected_weights
    }).sort_values("Peso recomendado", ascending=False)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.dataframe(
            format_percent_df(weights_df, ["Peso recomendado"]),
            use_container_width=True
        )

    with col2:
        weights_fig = create_weights_chart(selected_weights, assets)
        st.plotly_chart(weights_fig, use_container_width=True)

    st.divider()
    st.header("Indicadores por activo")

    asset_metrics = calculate_asset_metrics(
        returns,
        mean_returns,
        selected_weights,
        risk_free_rate
    )

    best_asset = asset_metrics.sort_values("Rentabilidad anual", ascending=False).iloc[0]["Activo"]
    lowest_vol_asset = asset_metrics.sort_values("Volatilidad anual", ascending=True).iloc[0]["Activo"]

    corr = returns.corr()
    avg_corr = corr.replace(1, np.nan).mean().sort_values()
    lowest_corr_asset = avg_corr.index[0]
    highest_corr_asset = avg_corr.index[-1]

    indicator_cols = st.columns(4)
    indicator_cols[0].metric("Mejor activo por rendimiento", str(best_asset))
    indicator_cols[1].metric("Activo de menor volatilidad", str(lowest_vol_asset))
    indicator_cols[2].metric("Menor correlación promedio", str(lowest_corr_asset))
    indicator_cols[3].metric("Mayor correlación promedio", str(highest_corr_asset))

    st.dataframe(
        format_percent_df(
            asset_metrics,
            [
                "Rentabilidad anual",
                "Volatilidad anual",
                "Peso recomendado",
                "Contribución al rendimiento"
            ]
        ),
        use_container_width=True
    )

    st.divider()
    st.header("Riesgo y correlación")

    corr_fig = create_correlation_heatmap(returns)
    st.plotly_chart(corr_fig, use_container_width=True)

    risk_summary_df = pd.DataFrame([{
        "Número de activos": len(assets),
        "Periodo inicial": str(start_date),
        "Periodo final": str(end_date),
        "Volatilidad promedio de activos": float((returns.std() * np.sqrt(252)).mean()),
        "Activo con menor correlación promedio": lowest_corr_asset,
        "Activo con mayor correlación promedio": highest_corr_asset,
        "Concentración": concentration
    }])

    st.dataframe(
        format_percent_df(risk_summary_df, ["Volatilidad promedio de activos"]),
        use_container_width=True
    )

    st.divider()
    st.header("Descarga de resultados")

    portfolio_metrics_df = pd.DataFrame([{
        "Criterio de optimización": selected_label,
        **selected_metrics,
        "Número de activos": len(assets),
        "Fecha inicial": str(start_date),
        "Fecha final": str(end_date),
        "Tasa libre de riesgo": risk_free_rate
    }])

    allocation_csv = weights_df.to_csv(index=False).encode("utf-8")
    metrics_csv = portfolio_metrics_df.to_csv(index=False).encode("utf-8")
    asset_metrics_csv = asset_metrics.to_csv(index=False).encode("utf-8")

    excel_bytes = to_excel_bytes({
        "Asignacion": weights_df,
        "Metricas_Portafolio": portfolio_metrics_df,
        "Indicadores_Activos": asset_metrics,
        "Resumen_Riesgo": risk_summary_df,
        "Precios": prices.reset_index(),
        "Rendimientos": returns.reset_index()
    })

    download_cols = st.columns(4)

    download_cols[0].download_button(
        label="Descargar asignación CSV",
        data=allocation_csv,
        file_name="asignacion_recomendada.csv",
        mime="text/csv"
    )

    download_cols[1].download_button(
        label="Descargar métricas CSV",
        data=metrics_csv,
        file_name="metricas_portafolio.csv",
        mime="text/csv"
    )

    download_cols[2].download_button(
        label="Descargar activos CSV",
        data=asset_metrics_csv,
        file_name="indicadores_por_activo.csv",
        mime="text/csv"
    )

    download_cols[3].download_button(
        label="Descargar Excel completo",
        data=excel_bytes,
        file_name="frontera_eficiente_resultados.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )


if __name__ == "__main__":
    main()
