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


def report_extremes(pivot: pd.DataFrame, anom: pd.DataFrame, top_n: int = 4) -> None:
    """Находит 2 самых холодных и 2 самых тёплых года и выводит вклад главных месяцев."""
    # Среднее для каждого года
    annual = pivot.mean(axis=1)
    # Среднеквадратичное отклонение для 12 месяцев
    std_m = anom.std()
    extremes = [("холодный", y) for y in annual.nsmallest(2).index] + [("тёплый", y) for y in annual.nlargest(2).index]
    print("\nГлавные экстремальные годы и месяцы, которые их сформировали:")
    for kind, year in extremes:
        delta = anom.loc[year]
        # Ничего не хардкодится, возрастание для теплых и холодных определяется true или false проверкой на то, что месяц холодный
        order = delta.sort_values(ascending=(kind == "холодный")).index[:top_n]
        print(f"\n{year} ({kind}, средняя {annual[year]:+.2f} °C):")
        for m in order:
            # делим отклонение конкретного месяца конкретного года по окну на отклонение месяца за всё время
            rarity = abs(delta[m]) / std_m[m] if std_m[m] > 0 else 0.0
            # чтобы не было проблем с нелогичными в 0.4 раза выше и тд
            rarity_label = (f"в пределах обычного ({rarity:.2f}x)" if rarity < 1.0 else f"в {rarity:.2f}x выше обычного")
            print(
                f"-{MONTHS[m]:9s} от нормы тех лет: {delta[m]:+6.2f} °C"
                f" | вклад в год: {delta[m] / 12:+.2f} °C"
                f" | редкость: {rarity_label}"
            )
