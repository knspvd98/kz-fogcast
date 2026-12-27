"""Registry of 19 active Kazakhstan aerodromes with IEM KZ__ASOS / AWC coverage."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Airport:
    icao: str
    name_ru: str
    name_en: str
    lat: float
    lon: float
    elevation_m: int
    region: str
    climate_zone: str  # basin | steppe | caspian | south


AIRPORTS: tuple[Airport, ...] = (
    Airport("UAAA", "Алматы", "Almaty", 43.352, 77.041, 681, "Алматы", "basin"),
    Airport("UACC", "Астана", "Astana", 51.022, 71.467, 355, "Астана", "steppe"),
    Airport("UAII", "Шымкент", "Shymkent", 42.364, 69.479, 422, "Шымкент", "south"),
    Airport("UATE", "Актау", "Aktau", 43.860, 51.092, 22, "Мангистау", "caspian"),
    Airport("UATG", "Атырау", "Atyrau", 47.122, 51.821, -22, "Атырау", "caspian"),
    Airport("UATT", "Актобе", "Aktobe", 50.246, 57.207, 225, "Актобе", "steppe"),
    Airport("UAKK", "Караганда", "Karaganda", 49.671, 73.334, 538, "Караганда", "steppe"),
    Airport("UAUU", "Костанай", "Kostanay", 53.207, 63.550, 181, "Костанай", "steppe"),
    Airport("UARR", "Уральск", "Uralsk", 51.151, 51.543, 38, "ЗКО", "steppe"),
    Airport("UAOO", "Кызылорда", "Kyzylorda", 44.707, 65.592, 131, "Кызылорда", "south"),
    Airport("UACP", "Петропавловск", "Petropavlovsk", 54.775, 69.183, 138, "СКО", "steppe"),
    Airport("UACK", "Кокшетау", "Kokshetau", 53.329, 69.595, 274, "Акмолинская", "steppe"),
    Airport("UADD", "Тараз", "Taraz", 42.854, 71.304, 664, "Жамбылская", "south"),
    Airport("UASP", "Павлодар", "Pavlodar", 52.195, 77.074, 125, "Павлодар", "steppe"),
    Airport("UAKD", "Жезказган", "Zhezkazgan", 47.708, 67.738, 381, "Улытау", "steppe"),
    Airport("UAAH", "Балхаш", "Balkhash", 46.893, 75.005, 440, "Караганда", "steppe"),
    Airport("UASS", "Семей", "Semey", 50.351, 80.234, 234, "Абай", "steppe"),
    Airport("UAAT", "Талдыкорган", "Taldykorgan", 45.125, 78.442, 602, "Жетысу", "basin"),
    Airport("UAIT", "Туркестан", "Turkestan", 43.311, 68.551, 301, "Туркестан", "south"),
)

AIRPORTS_BY_ICAO: dict[str, Airport] = {a.icao: a for a in AIRPORTS}
ICAO_LIST: tuple[str, ...] = tuple(a.icao for a in AIRPORTS)
