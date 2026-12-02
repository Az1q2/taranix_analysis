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


def report_seasons_and_water(pivot: pd.DataFrame, anom: pd.DataFrame) -> None:
    """Выводит связь месяцев/сезонов с годом и признаки влияния воды."""
    # Горизонтально простыми словами
    annual = pivot.mean(axis=1)
    annual_anom = anom.mean(axis=1)
    std_m = anom.std()

    # Корреляция Пирсона для месяца
    m_corr = ", ".join(
        f"{MONTHS[m]} ({r:+.2f})"
        for m, r in anom.corrwith(annual_anom).sort_values(ascending=False).head(4).items()
    )
    # Корреляция Пирсона для сезона и сортировка через лямбду функцию с обработкой обычного питон словаря
    s_corr = ", ".join(
        f"{name} ({r:+.2f})"
        for name, r in sorted(
            {n: anom[c].mean(axis=1).corr(annual_anom) for n, c in SEASONS.items()}.items(),
            key=lambda x: -x[1],
        )
    )
    print("\nСвязь с температурой всего года (от -1 до +1):")
    print(f"Топ месяцев: {m_corr}")
    print(f"По сезонам:  {s_corr}")

    # вертикально
    m_mean = pivot.mean()
    full_span = range(int(pivot.index.min()), int(pivot.index.max()) + 1)
    lag1 = anom.reindex(full_span).stack(future_stack=True).autocorr(lag=1)
    summer_std = std_m[[6, 7, 8]].mean()
    spread_ratio = std_m[[12, 1, 2]].mean() / summer_std if summer_std > 0 else 0.0

    print("\nПризнаки близости воды (океанического влияния):")
    print(f"Средняя температура за период:{annual.mean():+.2f} °C")
    # смягчает ли океан зиму
    print(
        f"Годовой размах (тепло - холод):{m_mean.max() - m_mean.min():.1f} °C"
        f"(от {MONTHS[int(m_mean.idxmin())]} {m_mean.min():+.1f} °C до {MONTHS[int(m_mean.idxmax())]} {m_mean.max():+.1f} °C)"
    )
    # греет ли вода осенью
    print(f"Инерция осени (Октябрь - Апрель): {m_mean[10] - m_mean[4]:+.1f} °C")
    # есть ли тепловая память
    print(f"Перенос аномалии на след. месяц: {lag1:+.2f}")
    # замерзает ли вода у берега зимой
    print(f"Зимний разброс сильнее летнего в: {spread_ratio:.2f} раза")



def main() -> None:
    files = sorted(DATA_DIR.glob("*.json"))
    if not files:
        print(f"В папке {DATA_DIR} нет JSON-файлов.")
        return

    for file_path in files:
        try:
            df = load_monthly_json(file_path)
            pivot, skipped, anom = prepare_anomalies(df)
            print(
                f"Станция: {file_path.stem} | Полных лет (по 12 мес.): "
                f"{len(pivot)} ({pivot.index.min()}–{pivot.index.max()})"
            )
            # показываем какие месяцы отбрасываем
            if not skipped.empty:
                skipped_str = ", ".join(f"{yr} ({int(r['nunique'])} мес.)" for yr, r in skipped.iterrows())
                print(f"Отброшены неполные годы: {skipped_str}")
            report_extremes(pivot, anom)
            report_seasons_and_water(pivot, anom)
        except ValueError as exc:
            print(f"[ПРОПУЩЕНО] {file_path.name}: {exc}")


if __name__ == "__main__":
    main()
