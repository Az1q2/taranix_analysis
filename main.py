from pathlib import Path
import json
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
MONTHS = {
    1: "Январь", 2: "Февраль", 3: "Март", 4: "Апрель",
    5: "Май", 6: "Июнь", 7: "Июль", 8: "Август",
    9: "Сентябрь", 10: "Октябрь", 11: "Ноябрь", 12: "Декабрь",
}
SEASONS = {
    "Зима (Дек-Фев)": [12, 1, 2],
    "Весна (Мар-Май)": [3, 4, 5],
    "Лето (Июн-Авг)": [6, 7, 8],
    "Осень (Сен-Ноя)": [9, 10, 11],
}


def load_monthly_json(path: Path) -> pd.DataFrame:
    """Читает JSON и проверяет, что он соответствует помесячной выгрузке Taranix."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"некорректный JSON ({exc})") from exc

    if not isinstance(payload, list) or not payload or not all(isinstance(x, dict) for x in payload):
        raise ValueError("должен быть непустой JSON-список объектов [...]")

    df = pd.DataFrame(payload)
    if "year" not in df.columns or "temperature" not in df.columns:
        raise ValueError("отсутствуют 'year' и/или 'temperature'")
    if "monthNumber" not in df.columns:
        raise ValueError("нет поля 'monthNumber' - требуется помесячная выгрузка")

    df = df[["year", "monthNumber", "temperature"]].apply(pd.to_numeric, errors="coerce").dropna()
    # Специальная проверка, целый ли год или месяц и в пределах от 1 до 12
    df = df[(df["year"] % 1 == 0) & (df["monthNumber"] % 1 == 0) & df["monthNumber"].between(1, 12)]
    if df.empty:
        raise ValueError("нет валидных строк")

    df["year"] = df["year"].astype(int)
    df["monthNumber"] = df["monthNumber"].astype(int)
    return df
