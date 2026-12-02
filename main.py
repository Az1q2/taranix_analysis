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


def prepare_anomalies(
    df: pd.DataFrame, epoch_years: int = 21
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Отбирает полные 12-месячные годы, строит матрицу год×месяц и считает отклонения от эпохи."""
    counts = df.groupby("year")["monthNumber"].agg(["count", "nunique"]).sort_index()
    valid_mask = (counts["count"] == 12) & (counts["nunique"] == 12)
    # Проверка условия на левой шапке после груп бая
    valid_years = counts.index[valid_mask]
    if len(valid_years) < 2:
        raise ValueError(f"найдено только {len(valid_years)} полных лет, нужно минимум 2")

    # Фиксируем через инверсию, что отбросили в итоге
    skipped = counts[~valid_mask]
    pivot = (
        df[df["year"].isin(valid_years)]
        .pivot(index="year", columns="monthNumber", values="temperature")
        .sort_index()
    )

    # Локальная норма эпохи за ~20 соседних лет (без самого текущего года)
    win = pivot.rolling(epoch_years, center=True, min_periods=2)
    baseline = (win.sum() - pivot) / (win.count() - 1)
    anom = pivot - baseline
    return pivot, skipped, anom
