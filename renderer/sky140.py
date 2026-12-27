"""Time is local standard time, east-positive longitude. Simplified clear sky."""

import datetime
import numpy as np


def solar(hour, date="2020-03-05", latitude=51.45, longitude=5.48, utc_offset=1):
    date = datetime.date.fromisoformat(date)
    g = (
        2
        * np.pi
        / (365 + int(datetime.date(date.year, 12, 31).timetuple().tm_yday == 366))
        * (date.timetuple().tm_yday - 1 + (hour - 12) / 24)
    )
    c, s = np.cos, np.sin
    equation = 229.18 * (
        0.000075 + 0.001868 * c(g) - 0.032077 * s(g) - 0.014615 * c(2 * g) - 0.040849 * s(2 * g)
    )
    dec = (
        0.006918
        - 0.399912 * c(g)
        + 0.070257 * s(g)
        - 0.006758 * c(2 * g)
        + 0.000907 * s(2 * g)
        - 0.002697 * c(3 * g)
        + 0.00148 * s(3 * g)
    )
    ha = np.deg2rad(15 * (hour - 12 - utc_offset) + longitude + equation / 4)
    lat = np.deg2rad(latitude)
    return np.array(
        [
            -c(dec) * s(ha),
            c(lat) * s(dec) - s(lat) * c(dec) * c(ha),
            s(lat) * s(dec) + c(lat) * c(dec) * c(ha),
        ]
    )


def atmosphere(nm, mu, cloud):
    if not 0 <= cloud <= 1:
        raise ValueError("cloud fraction")
    if mu <= 0:
        return np.zeros_like(nm, float), np.zeros_like(nm, float)
    w = nm / 1000.0
    m = 1 / (mu + 0.50572 * (6.07995 + np.degrees(np.arcsin(mu))) ** -1.6364)
    ray = 0.008735 * w**-4.08
    aerosol = 0.10 * (w / 0.55) ** -1.3
    solar = w**-5 / np.expm1(14387.77 / (5778 * w))
    T = np.exp(-m * (ray + aerosol))
    beam = solar * T * (1 - cloud)
    diffuse = solar * mu * ((1 - T) * 0.5 * (1 - cloud) + cloud * (0.25 + 0.15 * T))
    return beam, diffuse
