import math
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import requests
import yfinance as yf
import pandas as pd
import pandas_market_calendars as mcal

# ================= 설정 =================
TICKER = "SSO"
EMA_LEN = 20
ENV_PCT = 2.0
RSI_LEN = 14
RSI_1ST = 35
RSI_2ND = 30
BUY_BUDGET_KRW = 200000   # 1회 매수 예산 (30만 원으로 변경 시 300000)
ALERT_THRESHOLD = -4.0    # 직전 종가 대비 -4% 이내면 강조 알림
NTFY_TOPIC = os.environ["NTFY_TOPIC"]
BOT_MODE = os.environ.get("BOT_MODE", "loc")  # "check" 또는 "loc"
# ========================================

def send_ntfy(title, msg, priority="default"):
    resp = requests.post(
        f"https://ntfy.sh/{NTFY_TOPIC}",
        data=msg.encode("utf-8"),
        headers={"Title": title, "Priority": priority},
        timeout=15,
    )
    resp.raise_for_status()

def solve_rsi_price(target_rsi, c_prev, avg_gain_prev, avg_loss_prev):
    rs_target = target_rsi / (100 - target_rsi)
    loss_needed = (RSI_LEN - 1) * (avg_gain_prev / rs_target - avg_loss_prev)
    if loss_needed >= 0:
        return c_prev - loss_needed
    gain_allowed = (RSI_LEN - 1) * (avg_loss_prev * rs_target - avg_gain_prev)
    return c_prev + gain_allowed

def main():
    now_kst = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M KST")
    nyse = mcal.get_calendar("NYSE")
    today_ny = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d")
    is_holiday = nyse.schedule(start_date=today_ny, end_date=today_ny).empty

    # [모드 1] 오후 3시 시스템 점검 알림
    if BOT_MODE == "check":
        if is_holiday:
            market_status = f"휴장일 ({today_ny})"
            next_task = "20:00 주문 가이드 생략"
        else:
            market_status = "정상 개장 예정"
            next_task = "20:00 LOC 주문 가이드 발송"

        msg = (
            f"[SYSTEM] 정상 대기 ({now_kst})\n"
            f"- 대상 종목: {TICKER}\n"
            f"- 미국 증시: {market_status}\n"
            f"- 예정 작업: {next_task}"
        )
        send_ntfy(f"[{TICKER}] Daily System Check", msg, priority="low")
        print("오후 3시 시스템 점검 알림 전송 완료")
        return

    # [모드 2] 오후 8시 LOC 주문 가이드 (휴장일이면 무알림 종료)
    if is_holiday:
        print(f"미국 증시 휴장일 ({today_ny}) — 오후 8시 LOC 알림을 생략합니다.")
        return

    # 주가 & 환율 다운로드
    df = yf.download(TICKER, period="6mo", interval="1d", progress=False, auto_adjust=True)
    fx_df = yf.download("KRW=X", period="1mo", interval="1d", progress=False, auto_adjust=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if isinstance(fx_df.columns, pd.MultiIndex):
        fx_df.columns = fx_df.columns.get_level_values(0)

    close = df["Close"].dropna()
    fx = float(fx_df["Close"].dropna().iloc[-1])

    # 지표 계산 (전일 확정 종가 기준)
    ema20 = close.ewm(span=EMA_LEN, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / RSI_LEN, min_periods=RSI_LEN, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_LEN, min_periods=RSI_LEN, adjust=False).mean()

    c_prev = float(close.iloc[-1])
    ema_prev = float(ema20.iloc[-1])
    ag_prev = float(avg_gain.iloc[-1])
    al_prev = float(avg_loss.iloc[-1])
    rsi_prev = 100 - (100 / (1 + ag_prev / al_prev))
    last_date = close.index[-1].strftime("%Y-%m-%d")

    # 오늘 밤 LOC 가격 역산
    alpha = 2 / (EMA_LEN + 1)
    d = ENV_PCT / 100.0
    p_env = ((1 - d) * (1 - alpha) / (1 - (1 - d) * alpha)) * ema_prev
    p_rsi_1st = solve_rsi_price(RSI_1ST, c_prev, ag_prev, al_prev)
    p_rsi_2nd = solve_rsi_price(RSI_2ND, c_prev, ag_prev, al_prev)

    loc_1st = math.floor(min(p_env, p_rsi_1st) * 100) / 100
    loc_2nd = math.floor(min(p_env, p_rsi_2nd) * 100) / 100

    diff_1st = (loc_1st / c_prev - 1) * 100
    diff_2nd = (loc_2nd / c_prev - 1) * 100

    qty_1st = max(1, round(BUY_BUDGET_KRW / (loc_1st * fx)))
    qty_2nd = max(1, round(BUY_BUDGET_KRW / (loc_2nd * fx)))

    # 알림 메시지 생성 및 전송
    is_alert = (diff_1st >= ALERT_THRESHOLD) or (diff_2nd >= ALERT_THRESHOLD)
    status = "트리거 근접 - LOC 예약 권장" if is_alert else "여유 구간 - 주문 생략 가능"
    priority = "high" if is_alert else "default"

    msg = (
        f"[{TICKER} LOC ORDER GUIDE]\n"
        f"기준일시: {now_kst}\n"
        f"직전종가: ${c_prev:.2f} ({last_date} / RSI {rsi_prev:.1f})\n"
        f"상태: {status}\n\n"
        f"[1차 매수 | RSI <= {RSI_1ST}]\n"
        f"- 지정가: ${loc_1st:.2f} ({diff_1st:+.2f}%)\n"
        f"- 수량: {qty_1st}주 (예상 {qty_1st * loc_1st * fx:,.0f}원)\n\n"
        f"[2차 매수 | RSI <= {RSI_2ND}]\n"
        f"- 지정가: ${loc_2nd:.2f} ({diff_2nd:+.2f}%)\n"
        f"- 수량: {qty_2nd}주 (예상 {qty_2nd * loc_2nd * fx:,.0f}원)\n\n"
        f"* 적용환율: {fx:,.0f}원/USD"
    )

    send_ntfy(f"[{TICKER}] LOC Order Guide ({diff_1st:+.1f}%)", msg, priority=priority)
    print("LOC 주문 가이드 알림 전송 완료")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        now_kst = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M KST")
        err_msg = (
            f"[ERROR] 실행 오류 발생 ({now_kst})\n"
            f"- 실행 모드: {BOT_MODE}\n"
            f"- 오류 내용: {e}\n"
            f"- 조치 사항: GitHub Actions 실행 로그 확인 필요"
        )
        send_ntfy(f"[{TICKER}] System Error", err_msg, priority="urgent")
        raise
