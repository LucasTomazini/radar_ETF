import json
import os
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ==============================================================================
# CONFIGURAÇÕES OFICIAIS DO QUINTETO (VALIDADO EM 10 ANOS)
# ==============================================================================
ATIVOS = {
    "IVVB11": {"ticker": "IVVB11.SA", "rsi_min": 5.0, "rsi_max": 20.0},
    "SMAL11": {"ticker": "SMAL11.SA", "rsi_min": 5.0, "rsi_max": 20.0},
    "DIVO11": {"ticker": "DIVO11.SA", "rsi_min": 5.0, "rsi_max": 20.0},
    "GOLD11": {"ticker": "GOLD11.SA", "rsi_min": 5.0, "rsi_max": 20.0},
    "BOVA11": {"ticker": "BOVA11.SA", "rsi_min": 10.0, "rsi_max": 15.0},
}

FEATURES = ["rsi2", "ret_1d", "dist_sma200", "hv_20", "sp500_5d", "vix"]
VIX_MAX = 28.0
PROB_MIN = 0.50
STOP_LOSS_PCT = -2.0
MAX_DIAS = 3
PERIOD = "10y"
ARQUIVO_POSICAO = "posicao.json"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# ==============================================================================
# UTILITÁRIOS: TELEGRAM, POSIÇÃO E INDICADORES
# ==============================================================================
def enviar_telegram(mensagem: str) -> None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("⚠️ Secrets do Telegram não configurados. Mensagem:\n" + mensagem)
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": mensagem,
        "parse_mode": "Markdown",
    }
    resp = requests.post(url, json=payload, timeout=15)
    resp.raise_for_status()


def carregar_posicao() -> dict:
    if not os.path.exists(ARQUIVO_POSICAO):
        return {"aberta": False, "ativo": None, "ticker": None, "data_entrada": None, "preco_entrada": None}
    with open(ARQUIVO_POSICAO, "r", encoding="utf-8") as f:
        return json.load(f)


def salvar_posicao(pos: dict) -> None:
    with open(ARQUIVO_POSICAO, "w", encoding="utf-8") as f:
        json.dump(pos, f, indent=2, ensure_ascii=False)


def calcular_rsi(series: pd.Series, periodo: int = 2) -> pd.Series:
    delta = series.diff()
    ganho = delta.clip(lower=0).ewm(alpha=1 / periodo, min_periods=periodo, adjust=False).mean()
    perda = (-delta.clip(upper=0)).ewm(alpha=1 / periodo, min_periods=periodo, adjust=False).mean()
    rs = ganho / perda.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(100)


# ==============================================================================
# DADOS MACRO E BASE DOS ATIVOS
# ==============================================================================
def baixar_macro() -> pd.DataFrame:
    sp500 = yf.download("^GSPC", period=PERIOD, auto_adjust=True, progress=False)["Close"].squeeze()
    vix = yf.download("^VIX", period=PERIOD, auto_adjust=True, progress=False)["Close"].squeeze()

    macro = pd.DataFrame({
        "sp500_5d": sp500.pct_change(5) * 100,
        "vix": vix,
    }).ffill().dropna()
    macro.index = pd.to_datetime(macro.index).tz_localize(None)
    return macro


def preparar_df_ativo(ticker: str, macro_df: pd.DataFrame) -> pd.DataFrame:
    etf = yf.download(ticker, period=PERIOD, auto_adjust=True, progress=False)
    close = etf["Close"].squeeze()
    high = etf["High"].squeeze()

    df = pd.DataFrame({
        "close": close,
        "high": high,
        "sma200": close.rolling(200).mean(),
        "rsi2": calcular_rsi(close, 2),
        "max_2d": high.shift(1).rolling(2).max(),
        "ret_1d": close.pct_change() * 100,
        "hv_20": np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(252) * 100,
    })
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.join(macro_df, how="left").ffill()
    df["dist_sma200"] = ((df["close"] / df["sma200"]) - 1) * 100
    return df.dropna()


# ==============================================================================
# TREINO DO SVM (RBF) E PREVISÃO PARA O PREGÃO DE HOJE
# ==============================================================================
def avaliar_ativo_hoje(nome: str, cfg: dict, df: pd.DataFrame) -> dict | None:
    hoje = df.iloc[-1]
    rsi_hoje = float(hoje["rsi2"])

    # 1. Verifica gatilho técnico (acima da SMA200 e dentro da faixa de RSI(2))
    if not (hoje["close"] > hoje["sma200"] and cfg["rsi_min"] <= rsi_hoje < cfg["rsi_max"]):
        return None

    # 2. Monta histórico de trades encerrados (até 4 pregões atrás para evitar data leakage)
    trades = []
    i = 0
    limite = len(df) - MAX_DIAS - 1
    while i < limite:
        preco_ent = df["close"].iloc[i]
        rsi_val = df["rsi2"].iloc[i]
        if preco_ent > df["sma200"].iloc[i] and cfg["rsi_min"] <= rsi_val < cfg["rsi_max"]:
            dias_pos = MAX_DIAS
            preco_sai = df["close"].iloc[i + MAX_DIAS]
            for d in range(1, MAX_DIAS + 1):
                p_dia = df["close"].iloc[i + d]
                if p_dia > df["max_2d"].iloc[i + d] or ((p_dia / preco_ent) - 1) * 100 <= STOP_LOSS_PCT:
                    dias_pos = d
                    preco_sai = p_dia
                    break
            ret = ((preco_sai / preco_ent) - 1) * 100
            linha = {f: float(df[f].iloc[i]) for f in FEATURES}
            linha["Target"] = 1 if ret > 0 else 0
            trades.append(linha)
            i += dias_pos + 1
        else:
            i += 1

    df_trades = pd.DataFrame(trades)
    if len(df_trades) < 25:
        return None

    # 3. Treina o SVM (RBF) validado em todo o histórico e calcula a probabilidade de hoje
    modelo = make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True,
            class_weight={0: 1.8, 1: 1.0},
            random_state=42,
        ),
    )
    modelo.fit(df_trades[FEATURES], df_trades["Target"])

    X_hoje = pd.DataFrame([{f: float(hoje[f]) for f in FEATURES}])
    prob_ml = float(modelo.predict_proba(X_hoje)[0][1])

    return {
        "ativo": nome,
        "ticker": cfg["ticker"],
        "preco": float(hoje["close"]),
        "rsi2": rsi_hoje,
        "prob_ml": prob_ml,
        "data": df.index[-1].strftime("%Y-%m-%d"),
    }


# ==============================================================================
# FILTRO DE NOTÍCIAS (GOOGLE NEWS RSS + GEMINI)
# ==============================================================================
def buscar_manchetes(ativo: str) -> list[str]:
    termo = quote(f"{ativo} OR Ibovespa OR S&P500 OR mercado financeiro when:1d")
    url = f"https://news.google.com/rss/search?q={termo}&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        return [item.find("title").text for item in root.findall(".//item")[:10] if item.find("title") is not None]
    except Exception:
        return []


def consultar_gemini_noticias(ativo: str, vix: float) -> tuple[bool, str]:
    manchetes = buscar_manchetes(ativo)
    if not GEMINI_API_KEY or not manchetes:
        return True, "Filtro de notícias indisponível ou sem manchetes recentes (aprovado por padrão)."

    prompt = (
        f"Você é um gestor de risco quantitativo. Vamos comprar o ETF {ativo} na B3 agora (17h45) "
        f"para um swing trade de 1 a 3 dias (VIX atual: {vix:.2f}).\n"
        "Analise as manchetes de hoje abaixo e diga se existe algum CHOQUE AGUDO sistêmico "
        "(crise política grave, quebra de banco, guerra escalando hoje, circuit breaker ou pânico extremo) "
        "que justifique VETAR a compra hoje. Quedas normais de mercado NÃO são motivo de veto.\n\n"
        "Manchetes:\n- " + "\n- ".join(manchetes) + "\n\n"
        "Responda em EXATAMENTE uma linha no formato:\n"
        "APROVAR | <motivo curto em 1 frase>\n"
        "ou\n"
        "VETAR | <motivo curto em 1 frase>"
    )

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={GEMINI_API_KEY}"
    try:
        resp = requests.post(
            url,
            json={"contents": [{"parts": [{"text": prompt}]}]},
            timeout=20,
        )
        resp.raise_for_status()
        texto = resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        aprovado = not texto.upper().startswith("VETAR")
        return aprovado, texto
    except Exception as e:
        return True, f"Erro ao consultar Gemini ({e}) — operação liberada pelo modelo quant."


# ==============================================================================
# FLUXO PRINCIPAL (17h45)
# ==============================================================================
def main():
    agora_str = datetime.now().strftime("%d/%m/%Y %H:%M")
    macro_df = baixar_macro()
    vix_atual = float(macro_df["vix"].iloc[-1])
    pos = carregar_posicao()

    # --------------------------------------------------------------------------
    # MODO 1: GESTÃO DE POSIÇÃO ABERTA (VERIFICA SAÍDA)
    # --------------------------------------------------------------------------
    if pos.get("aberta"):
        ativo = pos["ativo"]
        ticker = pos["ticker"]
        preco_ent = float(pos["preco_entrada"])
        dt_ent = pd.Timestamp(pos["data_entrada"])

        df = preparar_df_ativo(ticker, macro_df)
        hoje = df.iloc[-1]
        preco_atual = float(hoje["close"])
        max_2d = float(hoje["max_2d"])
        ret_pct = ((preco_atual / preco_ent) - 1) * 100
        # Conta quantos pregões reais se passaram desde a data de entrada
        dias_pos = int((df.index > dt_ent).sum())

        motivo_saida = None
        if preco_atual > max_2d:
            motivo_saida = f"🎯 Alvo atingido (fechamento acima da máxima de 2 dias: R$ {max_2d:.2f})"
        elif ret_pct <= STOP_LOSS_PCT:
            motivo_saida = f"🛑 Stop-Loss de fechamento atingido ({ret_pct:+.2f}%)"
        elif dias_pos >= MAX_DIAS:
            motivo_saida = f"⏱️ Limite de tempo atingido ({dias_pos}º pregão)"

        if motivo_saida:
            msg = (
                f"📊 *[RADAR QUINTETO B3]* — {agora_str}\n\n"
                f"🔴 *VENDER AGORA: {ativo}*\n"
                f"• Motivo: {motivo_saida}\n"
                f"• Entrada: R$ {preco_ent:.2f} ({pos['data_entrada']})\n"
                f"• Preço atual: R$ {preco_atual:.2f}\n"
                f"• Resultado estimado: *{ret_pct:+.2f}%*\n\n"
                f"_Posição zerada automaticamente no controle._"
            )
            salvar_posicao({"aberta": False, "ativo": None, "ticker": None, "data_entrada": None, "preco_entrada": None})
        else:
            # Alvo projetado para o próximo pregão (máxima dos últimos 2 dias incluindo hoje)
            alvo_amanha = float(df["high"].iloc[-2:].max())
            msg = (
                f"📊 *[RADAR QUINTETO B3]* — {agora_str}\n\n"
                f"🟡 *MANTER POSIÇÃO: {ativo}* (Dia {dias_pos}/{MAX_DIAS})\n"
                f"• Entrada: R$ {preco_ent:.2f} | Atual: R$ {preco_atual:.2f} (*{ret_pct:+.2f}%*)\n"
                f"• Alvo de saída hoje era: R$ {max_2d:.2f}\n"
                f"• Alvo projetado para amanhã: R$ {alvo_amanha:.2f}\n"
                f"• Stop de fechamento (-2%): R$ {preco_ent * 0.98:.2f}"
            )

        enviar_telegram(msg)
        return

    # --------------------------------------------------------------------------
    # MODO 2: SEM POSIÇÃO ABERTA (BUSCA NOVO SINAL DE ENTRADA)
    # --------------------------------------------------------------------------
    if vix_atual >= VIX_MAX:
        msg = (
            f"📊 *[RADAR QUINTETO B3]* — {agora_str}\n\n"
            f"⛔ *COMPRAS BLOQUEADAS (TRAVA MACRO)*\n"
            f"• VIX atual: *{vix_atual:.2f}* (limite: {VIX_MAX:.0f})\n"
            f"• Ação: Permanecer 100% no CDI."
        )
        enviar_telegram(msg)
        return

    candidatos = []
    for nome, cfg in ATIVOS.items():
        df = preparar_df_ativo(cfg["ticker"], macro_df)
        res = avaliar_ativo_hoje(nome, cfg, df)
        if res and res["prob_ml"] >= PROB_MIN:
            candidatos.append(res)

    if not candidatos:
        msg = (
            f"📊 *[RADAR QUINTETO B3]* — {agora_str}\n\n"
            f"⚪ *SEM SINAL DE COMPRA HOJE*\n"
            f"• VIX atual: {vix_atual:.2f} (OK)\n"
            f"• Nenhum ETF do Quinteto passou no gatilho RSI(2) + SVM >= 50%.\n"
            f"• Ação: Permanecer no CDI."
        )
        enviar_telegram(msg)
        return

    # Seleciona o ativo com maior probabilidade no SVM (1 posição = 100%)
    melhor = max(candidatos, key=lambda x: x["prob_ml"])
    aprovado_ia, parecer_ia = consultar_gemini_noticias(melhor["ativo"], vix_atual)

    if aprovado_ia:
        salvar_posicao({
            "aberta": True,
            "ativo": melhor["ativo"],
            "ticker": melhor["ticker"],
            "data_entrada": melhor["data"],
            "preco_entrada": round(melhor["preco"], 2),
        })
        msg = (
            f"📊 *[RADAR QUINTETO B3]* — {agora_str}\n\n"
            f"🟢 *COMPRA APROVADA: {melhor['ativo']} (100%)*\n"
            f"• Preço atual: *R$ {melhor['preco']:.2f}*\n"
            f"• Probabilidade SVM: *{melhor['prob_ml'] * 100:.1f}%*\n"
            f"• RSI(2): {melhor['rsi2']:.1f} | VIX: {vix_atual:.2f}\n"
            f"• Stop de catástrofe sugerido (-4%): R$ {melhor['preco'] * 0.96:.2f}\n"
            f"• Filtro Gemini: _{parecer_ia}_\n\n"
            f"_Posição registrada em posicao.json. Acompanhamento automático amanhã às 17h45._"
        )
    else:
        msg = (
            f"📊 *[RADAR QUINTETO B3]* — {agora_str}\n\n"
            f"🟠 *SINAL VETADO PELO GEMINI: {melhor['ativo']}*\n"
            f"• Preço: R$ {melhor['preco']:.2f} | Prob. SVM: {melhor['prob_ml'] * 100:.1f}%\n"
            f"• Motivo do veto: _{parecer_ia}_\n"
            f"• Ação: Permanecer no CDI."
        )

    enviar_telegram(msg)


if __name__ == "__main__":
    main()
