"""
DONCHIAN 20/10 SAATLİK ALARM BOTU (GitHub Actions sürümü)
==========================================================
Strateji (hepsi SAATLİK MUM KAPANIŞINA göre):

  GİRİŞ  : Kapanış, Donchian 20 ÜST çizgisinin üstündeyse  -> AL alarmı
           Kapanış, Donchian 20 ALT çizgisinin altındaysa  -> SAT alarmı

  STOP   : Kapanış, Donchian 10 ÜST çizgisinin üstündeyse  -> açık SATIŞ için stop alarmı
           Kapanış, Donchian 10 ALT çizgisinin altındaysa  -> açık ALIŞ için stop alarmı

Donchian çizgileri, mevcut mumdan ÖNCEKİ N mumun en yüksek / en düşük değeridir.
(Mevcut mum hesaba katılırsa kapanış çizginin dışına hiç çıkamaz.)
TradingView'daki Donchian göstergesi mevcut mumu da içerir, bu yüzden oradaki
çizgiyle kıyaslarken bir önceki mumun çizgisine bakmalısın.

Her alarm, kırılımın İLK kapanışında bir kez gönderilir. Fiyat çizginin dışında
kapanmaya devam ederse her saat tekrar mesaj atılmaz.

Bot açık pozisyonunu bilmez: stop alarmı, pozisyon olsun olmasın tetiklenir.
"""

import os
import json
import datetime
import requests
import pandas as pd
import yfinance as yf

# ============== AYARLAR ==============

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

# Takip edilecek enstrümanlar: "GÖRÜNEN AD": "Yahoo Finance sembolü"
PAIRS = {
    "NATGAS": "NG=F",
    "AVAXUSD": "AVAX-USD",
}

FETCH_INTERVAL = "1h"     # Saatlik mumlar
LOOKBACK_PERIOD = "10d"   # Donchian 20 için yeterli geçmiş
ENTRY_LEN = 20            # Giriş kanalı
EXIT_LEN = 10             # Stop kanalı
SCAN_LAST_BARS = 12        # Son kaç kapanmış mum taransın (GitHub gecikirse sinyal kaçmasın)
STATE_FILE = "state.json"
LOCAL_TZ = "Europe/Istanbul"

# =======================================


def fmt(x: float) -> str:
    """Fiyatı enstrümana uygun basamakla yazar."""
    x = float(x)
    if abs(x) >= 100:
        return f"{x:.3f}"
    if abs(x) >= 10:
        return f"{x:.4f}"
    return f"{x:.5f}"


def drop_unclosed(df: pd.DataFrame) -> pd.DataFrame:
    """Henüz kapanmamış (oluşmakta olan) son mumu çıkarır."""
    df = df.copy()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    now = pd.Timestamp.now(tz="UTC")
    bar_end = df.index + pd.Timedelta(FETCH_INTERVAL)
    return df[bar_end <= now]


def add_donchian(df: pd.DataFrame) -> pd.DataFrame:
    """Önceki N mumun en yüksek / en düşük değerinden Donchian çizgilerini ekler."""
    df = df.copy()
    for n in (ENTRY_LEN, EXIT_LEN):
        df[f"up{n}"] = df["High"].rolling(n).max().shift(1)
        df[f"lo{n}"] = df["Low"].rolling(n).min().shift(1)
    return df


def compute_events(df: pd.DataFrame) -> pd.DataFrame:
    """Her mum için olayları hesaplar; sadece kırılımın İLK kapanışı True olur."""
    close = df["Close"]
    raw = pd.DataFrame({
        "buy_entry": close > df[f"up{ENTRY_LEN}"],
        "sell_entry": close < df[f"lo{ENTRY_LEN}"],
        "short_stop": close > df[f"up{EXIT_LEN}"],
        "long_stop": close < df[f"lo{EXIT_LEN}"],
    }).astype(bool)
    previous = raw.shift(1, fill_value=False)
    return raw & ~previous


def local_time(ts: pd.Timestamp) -> str:
    try:
        return ts.tz_convert(LOCAL_TZ).strftime("%d.%m.%Y %H:%M") + " (TSİ)"
    except Exception:
        return ts.strftime("%d.%m.%Y %H:%M") + " (UTC)"


def build_message(pair_name: str, row: pd.Series, bar_close_time: pd.Timestamp, fired: list) -> str:
    up20, lo20 = row[f"up{ENTRY_LEN}"], row[f"lo{ENTRY_LEN}"]
    up10, lo10 = row[f"up{EXIT_LEN}"], row[f"lo{EXIT_LEN}"]

    lines = [
        f"📊 {pair_name} - Saatlik Donchian Sinyali",
        f"Mum kapanışı: {local_time(bar_close_time)}",
        f"Kapanış fiyatı: {fmt(row['Close'])}",
        "",
    ]

    if "buy_entry" in fired:
        lines.append(f"🟢 AL sinyali: kapanış Donchian {ENTRY_LEN} üst çizgisinin ({fmt(up20)}) üstünde")
        lines.append(f"   Stop referansı (Donchian {EXIT_LEN} alt): {fmt(lo10)}")
    if "sell_entry" in fired:
        lines.append(f"🔴 SAT sinyali: kapanış Donchian {ENTRY_LEN} alt çizgisinin ({fmt(lo20)}) altında")
        lines.append(f"   Stop referansı (Donchian {EXIT_LEN} üst): {fmt(up10)}")
    if "short_stop" in fired:
        lines.append(f"🛑 Açık SATIŞ varsa STOP: kapanış Donchian {EXIT_LEN} üst çizgisinin ({fmt(up10)}) üstünde")
    if "long_stop" in fired:
        lines.append(f"🛑 Açık ALIŞ varsa STOP: kapanış Donchian {EXIT_LEN} alt çizgisinin ({fmt(lo10)}) altında")

    lines.append("")
    lines.append("⚠️ Otomatik emir değildir, sadece uyarıdır. Pozisyonunu sen yönetirsin.")
    return "\n".join(lines)


def send_telegram_message(text: str) -> bool:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[HATA] TELEGRAM_TOKEN veya TELEGRAM_CHAT_ID tanımlı değil (GitHub Secrets kontrol et).")
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        response = requests.post(url, data={"chat_id": TELEGRAM_CHAT_ID, "text": text}, timeout=10)
        if response.status_code != 200:
            print(f"[UYARI] Telegram mesajı gönderilemedi: {response.text}")
            return False
        return True
    except Exception as e:
        print(f"[HATA] Telegram gönderim hatası: {e}")
        return False


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2, default=str)


def already_alerted(state: dict, key: str, ts: pd.Timestamp) -> bool:
    last = state.get(key)
    if last is None:
        return False
    try:
        return pd.Timestamp(last) >= ts
    except Exception:
        return False


def check_pair(pair_name: str, ticker: str, state: dict) -> None:
    try:
        raw = yf.download(ticker, period=LOOKBACK_PERIOD, interval=FETCH_INTERVAL, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        if raw.empty:
            print(f"[{pair_name}] Veri gelmedi, atlanıyor.")
            return

        data = drop_unclosed(raw)
        if len(data) < ENTRY_LEN + 3:
            print(f"[{pair_name}] Kapanmış mum sayısı yetersiz ({len(data)}), atlanıyor.")
            return

        data = add_donchian(data)
        events = compute_events(data)

        last = data.iloc[-1]
        print(
            f"[{pair_name}] Son kapanan mum: {data.index[-1]} | Kapanış: {fmt(last['Close'])} | "
            f"D{ENTRY_LEN}: {fmt(last[f'lo{ENTRY_LEN}'])} - {fmt(last[f'up{ENTRY_LEN}'])} | "
            f"D{EXIT_LEN}: {fmt(last[f'lo{EXIT_LEN}'])} - {fmt(last[f'up{EXIT_LEN}'])}"
        )

        for ts in data.index[-SCAN_LAST_BARS:]:
            fired = [
                ev for ev in events.columns
                if bool(events.at[ts, ev]) and not already_alerted(state, f"{pair_name}:{ev}", ts)
            ]
            if not fired:
                continue

            bar_close_time = ts + pd.Timedelta(FETCH_INTERVAL)
            message = build_message(pair_name, data.loc[ts], bar_close_time, fired)
            if send_telegram_message(message):
                for ev in fired:
                    state[f"{pair_name}:{ev}"] = ts.isoformat()
                print(f"[{pair_name}] {fired} -> Telegram'a gönderildi ({ts}).")

    except Exception as e:
        print(f"[{pair_name}] HATA: {e}")


def main() -> None:
    print(f"Kontrol zamanı: {datetime.datetime.now()}")
    state = load_state()
    for pair_name, ticker in PAIRS.items():
        check_pair(pair_name, ticker, state)
    save_state(state)
    print("Kontrol tamamlandı.")


if __name__ == "__main__":
    main()
