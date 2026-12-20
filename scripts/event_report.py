"""
Ciftci Olay Analitigi ve Bildirim Kayit Raporlayicisi.

SQLite veritabanindaki (`data/events.db`) tum Telegram/WhatsApp bildirim
kayitlarini, teslimat durumlarini (SENT / FAILED / LOCAL_ONLY), mesaj
kimliklerini ve kapali dongu caydirma sonuclarini okuyarak:
  1) Terminale ozet istatistik yazdirir,
  2) Excel/tez icin CSV disa aktarir (`data/events_export.csv`),
  3) Tarayicida acilabilir sade bir HTML rapor uretir (`data/events_report.html`).

Kullanim:
  venv/bin/python scripts/event_report.py
  xdg-open data/events_report.html
"""
import argparse
import html
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from event_store import EventStore
from notifier import SPECIES_TR


def build_html(stats, db_path, html_path):
    total = stats["total_notifications"]
    by_st = stats["by_status"]
    sent = by_st.get("SENT", 0)
    failed = by_st.get("FAILED", 0)
    local_only = by_st.get("LOCAL_ONLY", 0)

    outcomes = stats["deterrence_outcomes"]
    eff = outcomes.get("EFFECTIVE", 0)
    esc = outcomes.get("ESCALATED", 0)
    eff_rate = f"{(eff / (eff + esc) * 100):.1f}%" if (eff + esc) > 0 else "—"

    species_rows = "\n".join(
        f"<tr><td>{html.escape(SPECIES_TR.get(sp, sp))}</td><td>{cnt}</td></tr>"
        for sp, cnt in sorted(stats["by_species"].items(), key=lambda x: -x[1])
    ) or "<tr><td colspan='2'>Henüz kayıt yok</td></tr>"

    sound_rows = "\n".join(
        f"<tr><td>{html.escape(SPECIES_TR.get(r['species'], r['species']))}</td>"
        f"<td><code>{html.escape(r['sound'])}</code></td>"
        f"<td>{r['effective']}</td><td>{r['escalated']}</td>"
        f"<td>{(r['effective'] / max(r['total'], 1) * 100):.0f}%</td></tr>"
        for r in stats["sound_stats"]
    ) or "<tr><td colspan='5'>Henüz kapalı döngü caydırma kaydı yok</td></tr>"

    html_dir = os.path.dirname(os.path.abspath(html_path))
    recent_rows = []
    for r in stats["recent_notifications"]:
        snap = r.get("snapshot_path") or ""
        if snap and os.path.isfile(snap):
            rel = os.path.relpath(os.path.abspath(snap), html_dir)
            thumb = f"<a href='{html.escape(rel)}' target='_blank'><img src='{html.escape(rel)}' class='thumb'/></a>"
        else:
            thumb = "—"
        sp = r.get("species") or "—"
        sp_tr = SPECIES_TR.get(sp, sp)
        recent_rows.append(
            f"<tr>"
            f"<td>#{r['id']}</td>"
            f"<td>{html.escape(str(r['ts_wall']))}</td>"
            f"<td>{html.escape(str(r['channel']))}</td>"
            f"<td><strong>{html.escape(str(r['status']))}</strong>"
            f"{' (HTTP ' + str(r['http_status']) + ')' if r.get('http_status') else ''}</td>"
            f"<td><code>{html.escape(str(r.get('remote_message_id') or '—'))}</code></td>"
            f"<td>{html.escape(sp_tr)}</td>"
            f"<td>{r['risk_score']:.0f} ({html.escape(str(r['risk_level']))})</td>"
            f"<td>{html.escape(str(r.get('sound_played') or '—'))}</td>"
            f"<td>{html.escape(str(r.get('deterrence_feedback') or '—'))}</td>"
            f"<td>{thumb}</td>"
            f"</tr>"
        )
    recent_html = "\n".join(recent_rows) or "<tr><td colspan='10'>Henüz bildirim kaydı yok</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<title>Olay ve Bildirim Kayıt Raporu</title>
<style>
  body {{ font-family: DejaVu Sans, Arial, sans-serif; color: #111; background: #fff; margin: 28px auto; max-width: 1180px; padding: 0 18px; }}
  h1 {{ font-size: 20px; margin: 0 0 4px 0; }}
  .sub {{ color: #555; font-size: 12.5px; margin-bottom: 20px; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .card {{ border: 1px solid #ccc; padding: 12px 14px; background: #fafafa; }}
  .card .k {{ font-size: 11.5px; color: #555; }}
  .card .v {{ font-size: 22px; font-weight: bold; margin-top: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1.5fr; gap: 18px; margin-bottom: 24px; }}
  h2 {{ font-size: 14.5px; margin: 0 0 8px 0; border-bottom: 1px solid #ddd; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border: 1px solid #ddd; padding: 6px 8px; text-align: left; vertical-align: middle; }}
  th {{ background: #f2f4f7; font-weight: bold; }}
  code {{ font-size: 11px; background: #f4f4f4; padding: 1px 4px; }}
  .thumb {{ width: 88px; height: auto; border: 1px solid #bbb; display: block; }}
</style>
</head>
<body>
  <h1>Otonom Yaban Hayvanı Algılama — Olay ve Bildirim Kayıt Raporu</h1>
  <div class="sub">Veritabanı: <code>{html.escape(db_path)}</code> · Kalıcı Telegram / WhatsApp teslimat ve kapalı döngü caydırma kayıtları</div>

  <div class="cards">
    <div class="card"><div class="k">Toplam Bildirim Kaydı</div><div class="v">{total}</div></div>
    <div class="card"><div class="k">İletilen / Yerel Kayıt</div><div class="v">{sent} / {local_only}</div></div>
    <div class="card"><div class="k">Başarısız İletim</div><div class="v">{failed}</div></div>
    <div class="card"><div class="k">Caydırma Etkinliği</div><div class="v">{eff_rate}</div></div>
  </div>

  <div class="grid2">
    <div>
      <h2>Tür Dağılımı</h2>
      <table><thead><tr><th>Tür</th><th>Adet</th></tr></thead><tbody>{species_rows}</tbody></table>
    </div>
    <div>
      <h2>Kapalı Döngü Ses Etkinliği</h2>
      <table>
        <thead><tr><th>Tür</th><th>Ses Dosyası</th><th>Etkili</th><th>Eskalasyon</th><th>Başarı</th></tr></thead>
        <tbody>{sound_rows}</tbody>
      </table>
    </div>
  </div>

  <h2>Son Bildirim Kayıtları (En Yeni 25)</h2>
  <table>
    <thead>
      <tr>
        <th>ID</th><th>Zaman (UTC)</th><th>Kanal</th><th>Durum</th><th>Mesaj ID</th>
        <th>Tür</th><th>Risk</th><th>Ses</th><th>Geri Bildirim</th><th>Fotoğraf</th>
      </tr>
    </thead>
    <tbody>{recent_html}</tbody>
  </table>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="SQLite olay/bildirim kayit raporlayicisi")
    ap.add_argument("--db", default="data/events.db")
    ap.add_argument("--csv-out", default="data/events_export.csv")
    ap.add_argument("--html-out", default="data/events_report.html")
    args = ap.parse_args()

    store = EventStore(db_path=args.db)
    stats = store.summary_stats()
    n_csv = store.export_csv(args.csv_out)
    html_doc = build_html(stats, args.db, args.html_out)

    os.makedirs(os.path.dirname(args.html_out) or ".", exist_ok=True)
    with open(args.html_out, "w", encoding="utf-8") as fh:
        fh.write(html_doc)

    print(f"[RAPOR] Veritabani: {args.db}")
    print(f"  Toplam bildirim : {stats['total_notifications']} | Durumlar: {stats['by_status']}")
    print(f"  Turler          : {stats['by_species']}")
    print(f"  Caydirma sonucu : {stats['deterrence_outcomes']}")
    print(f"  CSV disa aktarim: {args.csv_out} ({n_csv} satir)")
    print(f"  HTML rapor      : {args.html_out}")


if __name__ == "__main__":
    main()
