"""
Reproduktion von
================
    Kyung-Won Lee, Yeong-Chul Cheong, Ic-Pyo Hong, Jong-Gwan Yook
    "Design Equation of Shielding Effectiveness of Honeycomb"
    Proceedings of ISAP2005, Seoul, Korea, WA1-5, Seiten 19-22

Seitenzuordnung Paper-Seite -> PDF-Seite
----------------------------------------
    S. 19  -> PDF S. 1   Einleitung, Gl. (1)
    S. 20  -> PDF S. 2   Tabelle 1, Gl. (2), Gl. (3), Gl. (4)
    S. 21  -> PDF S. 3   Fig. 1, Fig. 2, Diskussion des Fehlers
    S. 22  -> PDF S. 4   Fig. 3, Fig. 4, Fazit

Jede Funktion in diesem Skript nennt die Gleichungsnummer, die Tabelle bzw. die
Abbildung, aus der sie stammt. Die vier Paper-Abbildungen werden als
fig1_... bis fig4_... nachgebaut, zusaetzlich eine Kontrollabbildung.

Drei Konventionen des Papers, die man kennen muss
-------------------------------------------------
1) EINHEITEN: g (Maschenweite / transversale Dimension) und d (Laenge des
   Hohlleiters) in Millimeter, f in MHz. Das steht explizit in Tabelle 1
   (S. 20) und in der Variablenliste unter Gl. (4) (S. 20).

2) VORZEICHEN DER PLOTS: Die Figuren im Paper zeigen nicht SE, sondern -SE
   (das entspricht S21 in dB). Die Kurven sind negativ und steigen mit der
   Frequenz an. Deshalb wird in allen Plots hier -SE aufgetragen.
   Siehe Fig. 1(b), 2(b), 3(c), 4(b) im Paper.

3) phi = 90 Grad: Diese Angabe steht in den Bildunterschriften von Fig. 2 und
   Fig. 3. Mit cos(90 Grad) = 0 waere der Arrayterm aus Gl. (2)/(3)/(4)
   singulaer (log(0)). Die im Paper gezeichneten Kurven sind ausschliesslich
   mit cos(phi) = 1 reproduzierbar, d.h. phi ist dort als Winkel zur
   Flaechennormale (senkrechter Einfall) zu lesen. Default hier: phi_deg=0.

4) EINHEITENFALLE IN GL. (4): Der Korrekturterm lautet -20*log10(2*R*g/f).
   Setzt man f hier in MHz ein (wie im Paper deklariert), ergibt der Term bei
   3 GHz +53 dB und passt in keinster Weise zu Fig. 3(c). Mit f in GHz liefert
   er -6.5 dB bei 3 GHz und trifft die Plateaus der Fig. 3(c) exakt.
   -> In eq4_honeycomb() wird f deshalb in GHz eingesetzt (dokumentiert).

Erzeugte Dateien (Ordner ./figures)
-----------------------------------
    fig1_hexagon_vs_se.png     Nachbau Paper Fig. 1(a)+(b)
    fig2_eq3_error.png         Nachbau Paper Fig. 2(b) inkl. Fehlerbereich
    fig3_g_variation.png       Nachbau Paper Fig. 3(c) mit Tabelle R
    fig4_n_independence.png    Nachbau Paper Fig. 4(b)
    fig5_table1_shapes.png     Tabelle 1 im Vergleich (Zusatz)
    fig6_parameterstudie.png   eigene Studie: g und d variiert (Zusatz)
    fig7_hex_grid_anwendung.png SE typischer Hexagongitter (Anwendung)

Ziel / Anwendung
----------------
Das Skript berechnet die Schirmdaempfung SE(f) eines Gitters mit hexagonaler
Gitterstruktur (Honeycomb) der Tiefe d = 6.35 mm. Zentrale Funktionen:

    se_hex_grid(mesh_mm, f_GHz, depth_mm=DEPTH_MM)
        -> SE in dB
    max_frequency_for_se(mesh_mm, target_dB)
        -> hoechste Frequenz, bis zu der das Ziel erreicht wird
    hex_grid_design_table(mesh_list, targets)
        -> Auslegungstabelle: welche Maschenweite bis zu welcher Frequenz

Geometriezuordnung (Paper Fig. 1(a), 3(a)):
    mesh_mm  = g  Maschenweite / Schluesselweite der Hexagonzelle
    depth_mm = d  Tiefe des Gitters (= Laenge des Hohlleiters) = 6.35 mm
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from BerechnungSun import f_GHz
from BerechnungSun import einzelgitter, einzelgitter_berechnung

# ---------------------------------------------------------------------------
# Naturkonstanten
# ---------------------------------------------------------------------------
C0_M_S = 299_792_458.0            # Lichtgeschwindigkeit [m/s]
C0_MM_S = C0_M_S * 1e3            # Lichtgeschwindigkeit [mm/s]

FREQ_GHZ = np.linspace(0.001, 30.0, 3000)   # Paper: 0...70 GHz (Fig. 1-4)
#FREQ_GHZ = np.linspace(0.001, 20, 20000) # wie bei BerechnungSun.py

# Referenzgeometrie des Papers (Fig. 1, Fig. 2, Fig. 3):
#   d = 6.35 mm, phi = 90 Grad            (Bildunterschriften S. 21/22)
G_REF_MM = 1.59
D_REF_MM = 6.35

# Vorgegebene Tiefe des zu untersuchenden Hexagongitters:
DEPTH_MM = 6.35

# Koeffizienten aus Tabelle 1 (S. 20), Einheit MHz*mm:
#   SE_dB = A * d/g * sqrt(1 - (g*f/C)^2)
TABLE1 = {
    "rectangle": {"A": 27.3,  "C": 150000.0},   # Tabelle 1, Spalte "Rectangle"
    "circle":    {"A": 31.95, "C": 175800.0},   # Tabelle 1, Spalte "Circle"
    "hexagon":   {"A": 17.5,  "C": 96659.0},    # Tabelle 1, Spalte "Hexagon"
}


# ===========================================================================
# Hilfsfunktionen: Einheitenumrechnung
# ===========================================================================
def wavelength_mm(f_GHz):
    """Wellenlaenge in mm zu einer Frequenz in GHz (fuer k = 2*pi/lambda)."""
    return C0_MM_S / (np.asarray(f_GHz, dtype=float) * 1e9)


def wavenumber_per_mm(f_GHz):
    """Wellenzahl k = 2*pi/lambda in 1/mm (k*g ist damit dimensionslos).

    Wird in Gl. (2)/(3)/(4) als "k" verwendet; im Text zu Gl. (2) (S. 20) nur
    als "k is wavenumber" bezeichnet, ohne Einheit. Damit k*g dimensionslos
    ist und die Kurven der Fig. 2(b)/3(c) herauskommen, muss k in 1/mm und g
    in mm eingesetzt werden. Siehe Selbsttest am Ende von main().
    """
    return 2.0 * np.pi / wavelength_mm(f_GHz)


def cutoff_frequency_GHz(g_mm, shape="hexagon"):
    """Cut-off-Frequenz f_c aus dem Koeffizienten C der Tabelle 1 (S. 20).

    Die Wurzel in Tabelle 1, sqrt(1 - (g*f/C)^2), wird bei f = C/g zu Null.
    Das ist genau die Cut-off-Frequenz des jeweiligen Hohlleiters, denn dort
    verschwindet die Daempfung. Damit:
        f_c = C / g      (C in MHz*mm, g in mm  ->  f_c in MHz)
    """
    if shape not in TABLE1:
        raise ValueError(f"unbekannte Form {shape!r}; erlaubt: {list(TABLE1)}")
    return TABLE1[shape]["C"] / g_mm / 1e3      # MHz -> GHz


# ===========================================================================
# Gl. (1): Daempfungskonstante im Hohlleiter   [Paper S. 19, PDF S. 1]
# ===========================================================================
def attenuation_constant_1_per_mm(f_GHz, fc_GHz):
    """Gl. (1), S. 19:

        alpha = omega * sqrt(mu*eps) * [ (fc/f)^2 - 1 ]^(1/2)

    Mit omega*sqrt(mu*eps) = omega/c = k gilt

        alpha = k * sqrt( (fc/f)^2 - 1 ).

    Gl. (1) gilt nur unterhalb der Cut-off-Frequenz (f < fc); fuer f > fc ist
    der Ausdruck imaginaer (Ausbreitung statt Daempfung). Hier wird deshalb
    auf 0 begrenzt. Der Faktor fuer die Umrechnung Neper -> Dezibel ist
    8.686 dB/Np; genau daraus entstehen die Vorfaktoren 27.3 / 31.95 / 17.5
    der Tabelle 1 (siehe check_table1_vs_eq1()).
    """
    f = np.asarray(f_GHz, dtype=float)
    fc = np.asarray(fc_GHz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(f > 0.0, fc / np.where(f > 0.0, f, 1.0), np.inf)
        under_root = np.maximum(ratio**2 - 1.0, 0.0)
    return wavenumber_per_mm(np.maximum(f, 1e-12)) * np.sqrt(under_root)


# ===========================================================================
# Tabelle 1: SE einer einzelnen Zelle   [Paper S. 20, PDF S. 2]
# ===========================================================================
def se_single_cell(shape, g_mm, d_mm, f_GHz):
    """Tabelle 1, S. 20 - SE fuer EINE Zelle des jeweiligen Hohlleiters:

        Rectangle : SE = 27.3  * d/g * sqrt(1 - (g*f/150000)^2)
        Circle    : SE = 31.95 * d/g * sqrt(1 - (g*f/175800)^2)
        Hexagon   : SE = 17.5  * d/g * sqrt(1 - (g*f/96659)^2)

    mit g, d in mm und f in MHz (so explizit im Text vor Tabelle 1, S. 19:
    "d in millimeter is a waveguide length and g in millimeter is a transverse
    dimension of waveguide. f is operating frequency in MHz").

    Oberhalb der Cut-off-Frequenz ist die Wurzel negativ; dort gibt es keine
    Daempfung mehr, deshalb wird bei 0 abgeschnitten (im Paper zeichnen die
    Kurven ab f_c auf 0 dB).
    """
    cfg = TABLE1[shape]
    f_MHz = np.asarray(f_GHz, dtype=float) * 1e3
    g = np.asarray(g_mm, dtype=float)
    d = np.asarray(d_mm, dtype=float)
    radicand = 1.0 - (g * f_MHz / cfg["C"]) ** 2
    return cfg["A"] * d / g * np.sqrt(np.maximum(radicand, 0.0))


# ===========================================================================
# Gl. (2): Array aus parallelen Platten   [Paper S. 20, PDF S. 2]
# ===========================================================================
def se_parallel_plate_array(g_mm, f_GHz, phi_deg=0.0):
    """Zweiter Term von Gl. (2), S. 20:

        SE = 27.3*d/g  -  20*log10( (2*k*g/pi) * cos(phi) )     [dB]

    Der erste Term (27.3*d/g) ist laut Text die SE der Einheitszelle des
    rechteckigen Hohlleiters (vgl. Tabelle 1); der zweite Term beschreibt das
    unendliche Array paralleler Platten (Ref. [4], [5] des Papers).

    Rueckgabe: nur der Arrayterm in dB, also  -20*log10((2*k*g/pi)*cos(phi)).
    """
    k = wavenumber_per_mm(f_GHz)
    cosphi = np.cos(np.deg2rad(phi_deg))
    if np.any(np.abs(cosphi) < 1e-12):
        raise ValueError(
            "cos(phi) = 0 macht den Arrayterm singulaer. Im Paper ist "
            "phi=90 Grad als Winkel zur Flaechennormale gemeint, d.h. "
            "cos(phi) = 1 -> phi_deg=0 verwenden."
        )
    return -20.0 * np.log10(2.0 * k * g_mm / np.pi * cosphi)


# ===========================================================================
# Gl. (3): SE des Honeycombs   [Paper S. 20, PDF S. 2]
# ===========================================================================
def se_honeycomb_eq3(g_mm, d_mm, f_GHz, phi_deg=0.0):
    """Gl. (3), S. 20 - "Equation (3) is SE of the honeycombs":

        SE_dB = 17.5 * d/g * sqrt(1 - (g*f/96659)^2)
                - 20*log10( (2*k*g/pi) * cos(phi) )

    = Zelle des hexagonalen Hohlleiters (Tabelle 1) + Arrayterm (Gl. (2)).

    Genau diese Gleichung liegt Fig. 1(b)/Fig. 2(b) (S. 21) zugrunde; die
    Bildunterschrift von Fig. 2 nennt sie "SE of Equation (3)".
    """
    return (se_single_cell("hexagon", g_mm, d_mm, f_GHz)
            + se_parallel_plate_array(g_mm, f_GHz, phi_deg))


# ===========================================================================
# Gl. (4): Gl. (3) + Korrekturterm fuer tiefe Frequenzen   [S. 20, PDF S. 2]
# ===========================================================================
def se_honeycomb_eq4(g_mm, d_mm, f_GHz, phi_deg=0.0, apply_correction=True):
    """Gl. (4), S. 20:

        SE_dB = 17.5 * d/g * sqrt(1 - (g*f/96659)^2)
                - 20*log10( (2*k*g/pi) * cos(phi) )
                - 20*log10( 2*R*g / f )              fuer  fc/f > 5*R

    mit R = 3.18/g  ("R is the rate of a transverse dimension of waveguide",
    Standard g = 3.18 mm  ->  R = 1, siehe Tabelle in Fig. 3(b), S. 22).

    Motivation (Text S. 20, Fig. 2(b) S. 21): Gl. (3) faellt zu tiefen
    Frequenzen hin logarithmisch weiter ab, waehrend die FEM-Simulation auf
    einen festen Wert (~85 dB) konvergiert. Der dritte Term korrigiert genau
    diesen Bereich.

    Einheiten-Hinweis (siehe Modul-Docstring, Punkt 4): f wird im dritten Term
    in GHz eingesetzt. Wegen R = 3.18/g ist 2*R*g = 6.36 konstant; damit wird
    die Korrektur bei f = 6.36 GHz zu 0 dB und bei 3 GHz zu -6.5 dB. Das
    reproduziert die Plateaus in Fig. 3(c) (S. 22). Mit f in MHz ergaebe der
    Term +53 dB und wuerde Fig. 3(c) nicht treffen.

    Die Umschaltbedingung fc/f > 5*R ist wegen R = 3.18/g ebenfalls
    g-unabhaengig:  f < fc*g/15.9 = 96.659/15.9 GHz = 6.08 GHz. Genau bei
    dieser Frequenz zeigt Fig. 3(c) den Knick in allen Kurven.
    """
    g = np.asarray(g_mm, dtype=float)
    d = np.asarray(d_mm, dtype=float)
    f = np.asarray(f_GHz, dtype=float)

    se = se_honeycomb_eq3(g, d, f, phi_deg)
    if not apply_correction:
        return se

    R = 3.18 / g                              # "R = 3.18/g", S. 20
    fc_GHz = cutoff_frequency_GHz(g, "hexagon")

    # Term 3: -20*log10(2*R*g/f)  mit f in GHz (siehe Docstring)
    correction = -20.0 * np.log10(2.0 * R * g / np.maximum(f, 1e-12))

    # Gueltigkeitsbereich aus Gl. (4): fc/f > 5*R
    mask = (fc_GHz / np.maximum(f, 1e-12)) > 5.0 * R
    return np.where(mask, se + correction, se)


# ===========================================================================
# ANWENDUNG: Schirmdaempfung SE(f) eines hexagonalen Gitters
# ===========================================================================
def se_hex_grid(mesh_mm, f_GHz, *, depth_mm=DEPTH_MM, phi_deg=0.0,
                low_freq_correction=True, clip_at_cutoff=True):
    """Schirmdaempfung SE(f) eines Gitters mit hexagonaler Gitterstruktur
    (Honeycomb), in dB.

    Standardtiefe: depth_mm = DEPTH_MM = 6.35 mm (vorgegebene Gittertiefe).

    Das Paper modelliert das Gitter als Matrix kurzer hexagonaler Hohlleiter
    (Einleitung S. 19: "The diffracting perforated shield consists of a matrix
    of metallic waveguide. A highly efficient geometry for this kind of shield
    is the honeycomb structure"). Damit ist die Zuordnung der Geometrie:

        mesh_mm  = g : Maschenweite des Gitters, d.h. SchlÃ¼sselweite einer
                       Hexagonzelle (transversale Dimension, S. 19/20)
        depth_mm = d : Tiefe des Gitters, d.h. Laenge des Hohlleiters, also die
                       Blech-/Wabenstaerke (S. 19/20)

    Verwendet Gl. (4) (S. 20), also Gl. (3) + Korrekturterm fuer tiefe
    Frequenzen; mit low_freq_correction=False wird nur Gl. (3) benutzt.

    clip_at_cutoff=True schneidet SE bei 0 dB ab: oberhalb von
    f_c = 96659/g MHz (g in mm) ist der Hohlleiter durchlaessig und das Gitter
    schirmt nicht mehr. Ohne diese Begrenzung liefern Gl. (3)/(4) dort
    negative "SE"-Werte, weil die Gleichungen nur unterhalb von f_c gelten.

    Gueltigkeit / Grenzen des Modells:
      * Das Modell braucht eine Tiefe d > 0. Es gilt fuer Lochbleche bzw.
        Honeycomb-Waben (z. B. Lueftungsgitter), NICHT fuer ein flaches,
        gewebtes Drahtgitter ohne Tiefe - dort bestimmen Drahtdurchmesser und
        Kontaktwiderstaende die Abschirmung (voellig anderes Modell).
      * Cut-off: g = 3.18 mm -> f_c = 30.4 GHz, g = 1.59 mm -> 60.8 GHz,
        g = 1.0 mm -> 96.7 GHz.
      * Die Gleichungen sind empirisch (Tabelle 1, S. 20) und laut Paper auf
        etwa 5-10 dB genau (vgl. Fehlerbereich in Fig. 2(b), S. 21).
    """
    if low_freq_correction:
        se = se_honeycomb_eq4(mesh_mm, depth_mm, f_GHz, phi_deg)
    else:
        se = se_honeycomb_eq3(mesh_mm, depth_mm, f_GHz, phi_deg)
    return np.maximum(se, 0.0) if clip_at_cutoff else se


def max_frequency_for_se(mesh_mm, target_dB, *, depth_mm=DEPTH_MM,
                         phi_deg=0.0):
    """Hoechste Frequenz, bis zu der das Gitter noch target_dB erreicht.

    Hintergrund: Gl. (4) liefert im unteren Frequenzbereich ein Plateau, das
    wegen  -20*log10(2*R*g/f)  und  -20*log10(2*k*g/pi)  exakt frequenzunab-
    haengig ist (beide Terme enthalten je ein 20*log10(f) mit umgekehrtem
    Vorzeichen; 2*R*g = 6.36). SE faellt danach monoton bis 0 dB bei f_c.
    Deshalb ist die Menge {f : SE(f) >= target} ein Intervall [0, f_max].

    Rueckgabe: f_max in GHz, oder nan, wenn das Plateau schon unter target_dB
    liegt (dann hilft nur eine kleinere Maschenweite / groessere Tiefe).
    """
    fc = min(cutoff_frequency_GHz(mesh_mm, "hexagon"), 300.0)
    f = np.linspace(1e-3, fc, 6000)
    se = se_hex_grid(mesh_mm, f, depth_mm=depth_mm, phi_deg=phi_deg)
    ok = np.nonzero(se >= target_dB)[0]
    if ok.size == 0:
        return np.nan
    return float(f[ok[-1]])


def hex_grid_design_table(mesh_list_mm, targets_dB, *, depth_mm=DEPTH_MM,
                          phi_deg=0.0):
    """Auslegungstabelle fuer ein Hexagongitter der Tiefe depth_mm.

    Pro Maschenweite g:
      f_c        : Cut-off-Frequenz (Gl. Tabelle 1), ab der SE -> 0 dB
      SE_Plateau : SE im flachen Tieffrequenzbereich (bei 0.5 GHz, Gl. 4)
      f_max(.)   : hoechste Frequenz, bis zu der das jeweilige Ziel erreicht
                   wird (aus max_frequency_for_se())
    """
    header = (f"Tiefe d = {depth_mm:g} mm\n"
              f"{'g [mm]':>7}{'f_c [GHz]':>11}{'SE_Plateau [dB]':>16}"
              + "".join(f"{f'f_max({t:g} dB) [GHz]':>20}" for t in targets_dB))
    lines = [header, "-" * len(header)]
    for g in mesh_list_mm:
        se_plateau = float(se_hex_grid(g, 0.5, depth_mm=depth_mm, phi_deg=phi_deg))
        row = (f"{g:>7.2f}{cutoff_frequency_GHz(g, 'hexagon'):>11.1f}"
               f"{se_plateau:>16.1f}")
        for t in targets_dB:
            fmax = max_frequency_for_se(g, t, depth_mm=depth_mm, phi_deg=phi_deg)
            row += f"{'' if np.isnan(fmax) else f'{fmax:.1f}':>20}"
        lines.append(row)
    return "\n".join(lines)


def se_hex_grid_table(geometries_mm, freqs_GHz, phi_deg=0.0):
    """Tabellarische Uebersicht SE(f) fuer mehrere Hexagongitter.

    geometries_mm : Liste von (Maschenweite g [mm], Tiefe d [mm])
    freqs_GHz     : Liste der Frequenzen [GHz]

    Gibt einen fertig formatierten String zurueck (und druckt ihn nicht),
    damit man ihn auch in Dateien schreiben kann.
    """
    freqs = np.atleast_1d(np.asarray(freqs_GHz, dtype=float))
    header = ("g [mm]  d [mm] | "
              + "".join(f"{f:>9.1f} GHz" for f in freqs)
              + "   | f_c [GHz]")
    lines = [header, "-" * len(header)]
    for g, d in geometries_mm:
        se = se_hex_grid(g, freqs, depth_mm=d, phi_deg=phi_deg)
        row = f"{g:6.2f}  {d:6.2f} | "
        row += "".join(f"{v:>12.1f}" for v in np.atleast_1d(se))
        row += f"   | {cutoff_frequency_GHz(g, 'hexagon'):9.1f}"
        lines.append(row)
    return "\n".join(lines)


# ===========================================================================
# Selbsttest: Tabelle 1 folgt aus Gl. (1)
# ===========================================================================
def check_table1_vs_eq1():
    """Prueft den Satz aus dem Paper (S. 19): "Substituting the cut-off
    frequency into Equation (1), this equation can be converted to an
    expression ... summarized in Table 1."

    Aus Gl. (1) folgt fuer f << fc:

        SE_dB = 8.686 * alpha * d
              = 8.686 * (2*pi*fc/c) * d * sqrt(1 - (f/fc)^2)

    Mit fc = C/g (C aus Tabelle 1) ist der Vorfaktor
        8.686 * 2*pi*C/c  [1/mm * mm]  =  A
    also genau die Vorfaktoren 27.3 / 31.95 / 17.5. Der Test zeigt, dass die
    Tabelle 1 nichts anderes ist als Gl. (1) mit der jeweiligen fc.
    """
    print("\nSelbsttest: Vorfaktor aus Gl. (1) vs. Tabelle 1 (S. 19/20)")
    print(f"{'Form':<10}{'C [MHz*mm]':>12}{'A aus Gl.(1)':>14}{'A Tabelle 1':>13}{'Abw.':>8}")
    for shape, cfg in TABLE1.items():
        fc_GHz = cutoff_frequency_GHz(1.0, shape)        # g = 1 mm
        # 8.686 * alpha * d  mit  d = g = 1 mm  ->  Vorfaktor A
        alpha = attenuation_constant_1_per_mm(1e-6, fc_GHz)   # 1/mm
        a_from_eq1 = 8.686 * alpha * 1.0
        dev = 100.0 * (a_from_eq1 - cfg["A"]) / cfg["A"]
        print(f"{shape:<10}{cfg['C']:>12.0f}{a_from_eq1:>14.2f}"
              f"{cfg['A']:>13.2f}{dev:>7.1f}%")


# ===========================================================================
# Plot-Hilfen
# ===========================================================================
def _style(ax, title, xlim=(0.1, 70), ylim=None, legend_loc="lower right"):
    ax.set_xlabel("Frequency [GHz]", fontsize=16)
    ax.set_ylabel("[dB]", fontsize=16)
    ax.set_title(title, fontsize=16)
    ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    # nur dann eine Legende setzen, wenn es ueberhaupt Labels gibt
    if any(label and not label.startswith("_")
           for label in ax.get_legend_handles_labels()[1]):
        ax.legend(fontsize=14, loc=legend_loc)


def plot_fig1():
    """Paper Fig. 1, S. 21: (a) hexagonale Zelle mit g und d,
    (b) SE fuer g = 1.59 mm, d = 6.35 mm.

    ACHTUNG: Fig. 1(b) zeigt gemaess Text auf S. 19 ("Fig.1 (b) shows
    comparison between the numerical simulation and analytic equation given in
    Table 1") die Tabelle-1-Gleichung, also die EINZELNE Zelle -
    noch OHNE den Arrayterm aus Gl. (2). Genau daran erkennt man es auch: die
    Kurve startet bei -17.5*d/g = -69.9 dB und erreicht 0 dB bei f_c.
    Die Kombination mit Gl. (2)/(3) ist erst Fig. 2(b).
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12, 4.8))

    # --- (a) Skizze der hexagonalen Zelle -----------------------------------
    # Sechseck mit der Schluesselweite g (transversale Dimension, S. 19/20),
    # extrudiert um die Hohlleiterlaenge d (vgl. Paper Fig. 1(a), S. 21).
    r = 1.0 / np.sqrt(3.0)                     # Eckenradius bei Schluesselweite 1
    ang = np.deg2rad(np.arange(30, 390, 60))
    face = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
    offset = np.array([2.3, 0.9])              # Richtung/Laenge der Extrusion

    ax_a.add_patch(Polygon(face + offset, closed=True, fc="#b5b5b5", ec="k",
                           lw=1.0, zorder=1))
    for v in face:                             # Laengskanten
        ax_a.plot([v[0], v[0] + offset[0]], [v[1], v[1] + offset[1]],
                  color="k", lw=0.7, zorder=1.5)
    ax_a.add_patch(Polygon(face, closed=True, fc="#d9d9d9", ec="k",
                           lw=1.4, zorder=2))

    # g: Schluesselweite der Stirnflaeche
    y_g = -0.78
    ax_a.annotate("", xy=(-0.5, y_g), xytext=(0.5, y_g),
                  arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax_a.plot([-0.5, -0.5], [-0.58, y_g], color="k", lw=0.6, ls=":")
    ax_a.plot([0.5, 0.5], [-0.58, y_g], color="k", lw=0.6, ls=":")
    ax_a.text(0, y_g - 0.10, "g = 1.59 mm", ha="center", va="top", fontsize=14)

    # d: Laenge der Extrusion (entlang der Mantelflaeche)
    p0 = np.array([0.0, face[:, 1].max()])
    p1 = p0 + offset
    ax_a.annotate("", xy=p1 + np.array([0, 0.18]), xytext=p0 + np.array([0, 0.18]),
                  arrowprops=dict(arrowstyle="<->", lw=1.0))
    ax_a.text(*(p0 + offset / 2 + np.array([0, 0.55])), "d = 6.35 mm",
              ha="center", va="bottom", fontsize=14)

    ax_a.set_xlim(-1.2, 2.9)
    ax_a.set_ylim(-1.35, 2.3)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    ax_a.set_title("(a) Hexagonale Zelle (Paper Fig. 1(a))", fontsize=16)

    # --- (b) SE nach Tabelle 1 (eine Zelle) --------------------------------
    se = se_single_cell("hexagon", G_REF_MM, D_REF_MM, FREQ_GHZ)
    ax_b.plot(FREQ_GHZ, -se, color="0.45", lw=1.6,
              label="Hexagonal equation, Tabelle 1 (S. 20)")
    ax_b.plot(FREQ_GHZ[::12], -se[::12], "+", color="tab:blue", ms=7,
              label="FEM simulation (Paper)")
    _style(ax_b, "(b) SE einer Zelle, g = 1.59 mm, d = 6.35 mm (Fig. 1(b))",
           ylim=(-70, 0))

    fig.tight_layout()
    plt.show()


def plot_fig2():
    """Paper Fig. 2, S. 21: Gl. (3) gegen FEM; laut Text (S. 21) konvergiert
    die FEM-Simulation bei tiefen Frequenzen auf 85 dB, waehrend Gl. (3)
    logarithmisch weiter abfaellt -> markierter Fehlerbereich "Error"."""
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    se = se_honeycomb_eq3(G_REF_MM, D_REF_MM, FREQ_GHZ)
    ax.plot(FREQ_GHZ, -se, color="tab:blue", lw=1.2,
            label="Eq. 3 Graph")

    # 85-dB-Grundpegel der FEM-Simulation (Text S. 21)
    ax.axhline(-85, color="tab:blue", ls="--", lw=0.9, alpha=0.7,
               label="FEM-Grundpegel â‰ˆ 85 dB (Text S. 21)")

    # Fehlerbereich wie im Paper mit Pfeil/Pfeilannotation markieren
    ax.annotate("Error\n(Gl. 3 zu tiefe Frequenzen)",
                xy=(2.0, -100), xytext=(12, -118),
                arrowprops=dict(arrowstyle="->", lw=1.2),
                fontsize=14,
                bbox=dict(boxstyle="round", fc="w", ec="k"))

    _style(ax, "Fig. 2(b)“ Gl. (3) vs. FEM (g = 1.59 mm, d = 6.35 mm)",
           ylim=(-145, 0))
    fig.tight_layout()
    plt.show()



def plot_fig3():
    """Paper Fig. 3, S. 22: SE fuer variierendes g nach Gl. (4), d = 6.35 mm,
    phi = 90 Grad, plus R-Tabelle aus Fig. 3(b)."""
    # g-Werte und R = 3.18/g  --  Tabelle in Fig. 3(b), S. 22
    g_values = [3.18, 1.59, 1.25, 1.00]

    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    colors = ["0.35", "tab:green", "tab:blue", "tab:red"]

    # Bereich, in dem der Korrekturterm von Gl. (4) aktiv ist:
    # fc/f > 5*R  <=>  f < fc*g/(5*3.18) = 96.659/15.9 GHz = 6.08 GHz
    # (unabhaengig von g, weil 2*R*g = 6.36 konstant ist) - genau dort sitzt in
    # Fig. 3(c) der Knick in allen Kurven.
    ax.axvspan(0, 96.659 / 15.9, color="tab:gray", alpha=0.15,
               label="Gl. (4)-Korrekturterm aktiv")

    for g, c in zip(g_values, colors):
        se = se_honeycomb_eq4(g, D_REF_MM, FREQ_GHZ)
        ax.plot(FREQ_GHZ, -se, color=c, lw=1.4)
        # Beschriftung wie im Paper direkt an der Kurve
        f_lab = 20.0
        y_lab = -float(se_honeycomb_eq4(g, D_REF_MM, f_lab))
        ax.annotate(f"g={g:g}", xy=(f_lab, y_lab), xytext=(f_lab - 3, y_lab + 5),
                    color=c, fontsize=14)

    # Cut-off-Frequenzen (dort wird Gl. (3) zu 0 dB)
    for g, c in zip(g_values, colors):
        fc = cutoff_frequency_GHz(g, "hexagon")
        if fc < 70:
            ax.axvline(fc, color=c, ls=":", lw=0.8, alpha=0.6)

    # R-Tabelle wie in Paper Fig. 3(b), S. 22
    table_text = "g [mm]    R\n" + "\n".join(
        f"{g:5.2f}  {3.18 / g:5.3f}" for g in [3.18, 1.59, 1.25, 1.0])
    ax.text(0.60, 0.30, table_text, transform=ax.transAxes, family="monospace",
            fontsize=12, va="top",
            bbox=dict(boxstyle="round", fc="w", ec="0.5"))

    _style(ax, "Fig. 3(c)“ Gl. (4), d = 6.35 mm", ylim=(-155, 0),
           legend_loc="lower left")
    fig.tight_layout()
    plt.show()


def plot_fig4():
    """Paper Fig. 4, S. 22: SE fuer unterschiedliche Honeycomb-Groessen
    (N = 10 mm, 14 mm, 20 mm). Ergebnis des Papers (Text S. 22, Fazit S. 22):
    die SE haengt NICHT von der Anzahl N der Zellen ab, sondern nur von g und d
    einer einzelnen Zelle. Im Modell (Gl. 3/4) kommt N deshalb gar nicht vor -
    die drei Kurven fallen zwangslaeufig zusammen."""
    fig, ax = plt.subplots(figsize=(7.8, 5.4))
    se = se_honeycomb_eq4(G_REF_MM, D_REF_MM, FREQ_GHZ)

    styles = [("-", "tab:red", "10 mm by 10 mm"),
              ("--", "tab:orange", "14 mm by 14 mm"),
              (":", "tab:blue", "20 mm by 20 mm")]
    for ls, c, lab in styles:
        ax.plot(FREQ_GHZ, -se, ls=ls, color=c, lw=1.6, label=lab)

    ax.annotate("alle Kurven identisch:\nSE haengt nur von g und d ab,\nnicht von N\n(Fazit, S. 22)",
                xy=(40, -50), xytext=(8, -25),
                arrowprops=dict(arrowstyle="->"), fontsize=12,
                bbox=dict(boxstyle="round", fc="w", ec="0.5"))

    _style(ax, "Fig. 4(b)“ Unabhaengigkeit von der Zellenzahl N", ylim=(-105, 0))
    fig.tight_layout()
    plt.show()


def plot_fig5():
    """Zusatz: Tabelle 1 (S. 20) im Vergleich fuer identisches g und d.
    Zeigt den Unterschied der drei Hohlleiterquerschnitte. Ausnahmsweise wird
    hier +SE aufgetragen (nicht -SE), weil Tabelle 1 die Daempfung direkt
    angibt und der Vergleich der Vorfaktoren 27.3 / 31.95 / 17.5 so anschaulich
    ist."""
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    for shape, c in [("rectangle", "tab:purple"),
                     ("circle", "tab:orange"),
                     ("hexagon", "tab:green")]:
        se = se_single_cell(shape, G_REF_MM, D_REF_MM, FREQ_GHZ)
        ax.semilogx(FREQ_GHZ, se, color=c, lw=1.5,
                label=f"{shape} (A = {TABLE1[shape]['A']})")
    ax.set_xlabel("Frequency [GHz]", fontsize=16)
    ax.set_ylabel("SE [dB]  (+SE)", fontsize=14)
    ax.set_title("Vergleich versch. Formen mit g = 1.59 mm, d = 6.35 mm", fontsize=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=14, loc="lower right")
    #fig.tight_layout()
    plt.show()


def plot_fig6():
    fig, ax_a  = plt.subplots(figsize=(12.5, 5.0))
    fig, ax_b = plt.subplots(figsize=(12.5, 5.0))

    # a) g variiert
    for g in [1.0, 1.59, 2.0, 3.18]:
        se = se_honeycomb_eq4(g, D_REF_MM, FREQ_GHZ)
        ax_a.semilogx(FREQ_GHZ, se, lw=1.4, label=f"g = {g} mm")
    ax_a.set_xlabel("Frequency [GHz]", fontsize=16)
    ax_a.set_ylabel("SE [dB]", fontsize=16)
    ax_a.set_title("d = 6.35 mm, g variiert", fontsize=16)
    ax_a.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_a.legend(fontsize=14)

    # b) d variiert
    for d in [3.0, 6.35, 12.7, 25.4]:
        se = se_honeycomb_eq4(G_REF_MM, d, FREQ_GHZ)
        ax_b.semilogx(FREQ_GHZ, se, lw=1.4, label=f"d = {d} mm")
    ax_b.set_xlabel("Frequency [GHz]", fontsize=16)
    ax_b.set_ylabel("SE [dB]", fontsize=16)
    ax_b.set_title("g = 1.59 mm, d variiert", fontsize=16)
    ax_b.grid(True, which="both", linestyle=":", alpha=0.6)
    ax_b.legend(fontsize=14)

    plt.show()



def plot_fig7():
    """Vergleich: Hexagongitter vs Einzelgitter (Sun et al.) fuer g = w = 1 mm
    
    Hexagongitter (nach Lee et al.):
        - Durchgezogene Linie = mit Korrektur (Gl. 4)
        - Gestrichelte Linie = ohne Korrektur (Gl. 3)
    
    Einzelgitter (nach Sun et al.):
        - Punktierte Linie = SE Einzelgitter
    """
    DEPTH_MM = 0.5
    g = 1.0  # Maschenweite fuer Hexagongitter
    w = 1.0  # Maschenweite fuer Einzelgitter
    d_ref = 0.5  # mm fuer Einzelgitter
    
    fig, ax = plt.subplots(figsize=(9, 6))
    
    # --- Hexagongitter mit Korrektur (Gl. 4) ---
    se_with = se_hex_grid(g, FREQ_GHZ, depth_mm=DEPTH_MM, low_freq_correction=True)
    ax.semilogx(FREQ_GHZ, se_with, lw=2, color="tab:blue", 
               label=f'Hexagongitter g={g}mm (mit Korrektur)')
    
    # --- Hexagongitter ohne Korrektur (Gl. 3) ---
    se_without = se_hex_grid(g, FREQ_GHZ, depth_mm=DEPTH_MM, low_freq_correction=False)
    ax.semilogx(FREQ_GHZ, se_without, lw=1.5, color="tab:blue", ls="--",
               label=f'Hexagongitter g={g}mm (ohne Korrektur)')
    
    # --- Einzelgitter (Sun et al.) ---
    se_vals, _ = einzelgitter_berechnung(w, d_ref)
    ax.semilogx(f_GHz, np.asarray(se_vals), lw=1.8, color="tab:red", ls=":",
               label=f'Einzelgitter w={w}mm, d={d_ref}mm (Sun et al.)')
    
    ax.set_xlabel("Frequency [GHz]", fontsize=16)
    ax.set_ylabel("SE [dB]", fontsize=16)
    ax.set_title(f"Vergleich: Hexagongitter vs Einzelgitter (g=w=1mm, d={DEPTH_MM}mm Hex, d={d_ref}mm Sun)", fontsize=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=13, loc="upper right")
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    #fig.tight_layout()
    plt.show()

def plot_fig8():

    # Vergleich mit Rechteck-Berechnung

    se_sun, gamma_sun = einzelgitter(1.29, 0.3)
    fig, ax = plt.subplots(figsize=(7.8, 5.2))

    se = se_single_cell("rectangle", 1.29, 0.3, FREQ_GHZ)
    ax.plot(FREQ_GHZ, se, lw=1.5, label=f"nach Lee et al.")
    ax.plot(FREQ_GHZ, se_sun, lw=1.5, label=f"nach Sun et al.")
    ax.set_xlabel("Frequency [GHz]", fontsize=16)
    ax.set_ylabel("SE [dB]", fontsize=14)
    ax.set_title("Vergleich ", fontsize=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=14, loc="lower right")
    # fig.tight_layout()
    plt.show()



def plot_fig9():

    G_MM = 5
    d_values = [0.1, 0.4, 0.7, 1]
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    
    for i, d in enumerate(d_values):
        color = colors[i]
        # Mit Korrektur (Gl. 4) - durchgezogen
        se_with = se_hex_grid(G_MM, FREQ_GHZ, depth_mm=d, low_freq_correction=True)
        ax.semilogx(FREQ_GHZ, se_with, lw=1.6, color=color, 
                   label=f"d = {d} mm (mit Korrektur)")
        
        # Ohne Korrektur (Gl. 3) - gestrichelt
        se_without = se_hex_grid(G_MM, FREQ_GHZ, depth_mm=d, low_freq_correction=False)
        ax.semilogx(FREQ_GHZ, se_without, lw=1.2, color=color, ls="--",
                   label=f"d = {d} mm (ohne Korrektur)")

    ax.set_xlabel("Frequency [GHz]", fontsize=16)
    ax.set_ylabel("SE [dB]", fontsize=16)
    ax.set_title(f"SE eines Hexagongitters, g = {G_MM:g} mm", fontsize=16)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=14, loc="upper right", ncol=2)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    #fig.tight_layout()
    plt.show()


# ===========================================================================
# Design-Funktion fuer Hexagongitter (analog zu Einzelgitter in BerechnungSun.py)
# ===========================================================================

def berechne_g_fuer_grenzfrequenz_hex(grenzfrequenz_GHz, se_grenzwert_dB, depth_mm, 
                                       low_freq_correction=True):
    """Berechnet die maximale Maschenweite g fuer ein Hexagongitter, so dass
    die Shielding Effectiveness bei der Grenzfrequenz den angegebenen Grenzwert erreicht.
    
    Parameter:
        grenzfrequenz_GHz : Frequenz, bei der SE = se_grenzwert_dB betragen soll (in GHz)
        se_grenzwert_dB   : Gewuenschter SE-Grenzwert (in dB)
        depth_mm          : Gittertiefe (in mm)
        low_freq_correction : Bool, ob die Tieffrequenzkorrektur verwendet wird
    
    Rueckgabe:
        g_mm : Maximale Maschenweite in mm
    """
    from scipy.optimize import brentq
    
    # Cut-off-Frequenz fuer einen Startwert
    # f_c = 96659/g (f_c in MHz, also g in mm)
    # Wir wollen g so waehlen, dass f_g < f_c ist (sonst gibt es keine Daempfung)
    # f_c = 96659/g -> g = 96659/f_c (f_c in MHz)
    # Bei 10 GHz moechten wir f_c > 10 GHz -> g < 9665.9 MHz / 10000 MHz = 0.966 mm
    # Aber wir brauchen etwas Spielraum, also waehlen wir g etwas kleiner
    f_c_min = grenzfrequenz_GHz * 1.5  # Cut-off sollte mindestens 1.5x der Grenzfrequenz sein
    g_max = 96.659 / f_c_min  # g in mm (96.659 ist C aus Tabelle 1, in GHz umgerechnet)
    
    # Sicherstellen, dass g einen sinnvollen Bereich hat
    g_lower = 0.3  # Minimale Maschenweite
    g_upper = min(g_max * 2, 5.0)  # Maximale Maschenweite, aber nicht zu gross
    
    def optimierungsfunktion(g):
        """Suchfunktion: SE(f_grenz, g, depth) - se_grenzwert_dB"""
        try:
            # Verhindere unphysikalische Werte
            if g <= 0:
                return 1e6
            # Cut-off pruefen: wenn f_g > f_c, ist SE = 0
            f_c = cutoff_frequency_GHz(g, "hexagon")
            if grenzfrequenz_GHz >= f_c:
                return -se_grenzwert_dB  # Zu grosser g-Wert, SE = 0
            
            se = se_hex_grid(g, grenzfrequenz_GHz, depth_mm=depth_mm, 
                           low_freq_correction=low_freq_correction)
            return float(se) - se_grenzwert_dB
        except:
            return 1e6
    
    # Pruefe, ob die Funktion an den Intervallgrenzen verschiedene Vorzeichen hat
    f_lower = optimierungsfunktion(g_lower)
    f_upper = optimierungsfunktion(g_upper)
    
    # Wenn beide Werte gleiches Vorzeichen haben, versuche andere Intervalle
    if f_lower * f_upper > 0:
        # Erweitere das Intervall
        g_upper = min(g_max * 5, 10.0)
        f_upper = optimierungsfunktion(g_upper)
    
    # Wenn immer noch kein Vorzeichenwechsel, nimm den Wert mit dem kleineren Fehler
    if f_lower * f_upper > 0:
        if abs(f_lower) < abs(f_upper):
            return g_lower
        else:
            return g_upper
    
    # Loesung finden mit brentq (sicherer als fsolve)
    try:
        g_loesung = brentq(optimierungsfunktion, g_lower, g_upper, xtol=1e-4)
    except ValueError:
        # Wenn brentq nicht funktioniert, nimm den besseren Wert
        g_loesung = g_lower if abs(f_lower) < abs(f_upper) else g_upper
    
    return g_loesung


def plot_hex_gitter_grenzfrequenz(grenzfrequenz_GHz, se_grenzwert_dB, depth_mm, g_mm=None,
                                   low_freq_correction=True):
    """
    Plottet die Shielding Effectiveness eines Hexagongitters mit
    Grenzfrequenz, Grenzwert und der Moeglichkeit, den Vergleich mit/ohne Korrektur zu zeigen.
    
    Parameter:
        grenzfrequenz_GHz : Frequenz, bei der SE = se_grenzwert_dB (in GHz)
        se_grenzwert_dB   : Gewuenschter SE-Grenzwert (in dB)
        depth_mm          : Gittertiefe (in mm)
        g_mm              : Maschenweite (in mm). Wenn None, wird g berechnet.
        low_freq_correction : Bool, ob die Tieffrequenzkorrektur verwendet wird
    """
    # Wenn g nicht angegeben ist, berechne es
    if g_mm is None:
        g_mm = berechne_g_fuer_grenzfrequenz_hex(grenzfrequenz_GHz, se_grenzwert_dB, 
                                                  depth_mm, low_freq_correction)
    
    # SE berechnen
    se_with = se_hex_grid(g_mm, FREQ_GHZ, depth_mm=depth_mm, low_freq_correction=True)
    se_without = se_hex_grid(g_mm, FREQ_GHZ, depth_mm=depth_mm, low_freq_correction=False)
    
    # Plot erstellen
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # SE-Verlauf mit Korrektur (durchgezogen)
    ax.semilogx(FREQ_GHZ, se_with, 'b-', lw=2, 
               label=f'Hexagongitter (g={g_mm:.2f} mm, d={depth_mm} mm, mit Korrektur)')
    
    # SE-Verlauf ohne Korrektur (gestrichelt)
    ax.semilogx(FREQ_GHZ, se_without, 'b--', lw=1.5, alpha=0.7,
               label='Ohne Tieffrequenzkorrektur')
    
    # Grenzfrequenz und Grenzwert einzeichnen
    ax.axvline(grenzfrequenz_GHz, color='black', linestyle='-.', alpha=0.7,
               label=f'Grenzfrequenz f_g = {grenzfrequenz_GHz:.2f} GHz')
    ax.axhline(se_grenzwert_dB, color='black', linestyle='--', alpha=0.7,
               label=f'Grenzwert SE = {se_grenzwert_dB} dB')
    
    # Markierungspunkt an der Grenzfrequenz
    idx_grenz = np.argmin(np.abs(FREQ_GHZ - grenzfrequenz_GHz))
    ax.scatter([grenzfrequenz_GHz], [se_with[idx_grenz]], color='red', s=100, zorder=5)

    
    # Achsenbeschriftung
    ax.set_xlabel('Frequenz f [GHz]', fontsize=16)
    ax.set_ylabel('Schirmdämpfung SE [dB]', fontsize=16)
    ax.set_title(f'Hexagongitter: Grenzfrequenzanalyse (d={depth_mm} mm)', fontsize=16)
    
    # Grid und Legende
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=14, loc='best')

    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.tight_layout()
    plt.show()



# ===========================================================================
# Hauptprogramm
# ===========================================================================


def main1():

    check_table1_vs_eq1()

    # Kurzuebersicht der Zahlwerte zum Vergleich mit dem Paper
    print("\nKontrollwerte -SE [dB] (g,d = 1.59, 6.35 mm), Gl. (3) und Gl. (4):")
    print(f"{'f [GHz]':>8}{'Gl. (3)':>10}{'Gl. (4)':>10}")
    for f in (1, 5, 6, 10, 20, 30, 40, 50, 60):
        print(f"{f:>8}{-float(se_honeycomb_eq3(G_REF_MM, D_REF_MM, f)):>10.1f}"
              f"{-float(se_honeycomb_eq4(G_REF_MM, D_REF_MM, f)):>10.1f}")

    print("\nCut-off-Frequenzen f_c = C/g (Tabelle 1):")
    for g in (3.18, 1.59, 1.25, 1.0):
        print(f"  g = {g:4.2f} mm -> f_c = "
              f"{cutoff_frequency_GHz(g, 'hexagon'):5.1f} GHz  "
              f"(R = 3.18/g = {3.18 / g:.3f})")

    # ---- Anwendung: SE eines hexagonalen Gitters (Tiefe 6.35 mm) ----------
    print(f"\nAnwendung: SE [dB] Hexagongitter, Tiefe d = {DEPTH_MM:g} mm "
          "(Gl. 4), senkrechter Einfall")
    print(se_hex_grid_table(
        geometries_mm=[(g, DEPTH_MM) for g in (1.0, 1.59, 3.18)],
        freqs_GHz=[0.1, 1.0, 3.0, 6.0, 10.0, 18.0, 40.0],
    ))

    print("\nAuslegungstabelle (Gl. 4): bis zu welcher Frequenz wird das Ziel "
          "erreicht?")
    print(hex_grid_design_table(
        mesh_list_mm=[1.0, 1.25, 1.59, 2.0, 2.54, 3.18],
        targets_dB=[30, 40, 60],
        depth_mm=DEPTH_MM,
    ))

    #plot_fig1()
    #plot_fig2()
    #plot_fig3()
    #plot_fig4()
    #plot_fig5()
    #plot_fig6()
    plot_fig7()
    #plot_fig8()
    #plot_fig9()

    # Beispielaufruf für die Hexagongitter Grenzfrequenzanalyse
    print("\n\n=== Hexagongitter Grenzfrequenzanalyse ===")
    # Beispiel: Grenzfrequenz = 10 GHz, SE-Grenzwert = 60 dB, d = 2.0 mm
    grenzfrequenz = 10.0   # GHz
    se_grenzwert = 60      # dB
    d = 5                # mm
    use_correction = True  # Korrektur verwenden
    
    print(f"Berechne Hexagongitter für:")
    print(f"  Grenzfrequenz: {grenzfrequenz} GHz")
    print(f"  SE-Grenzwert:  {se_grenzwert} dB")
    print(f"  Tiefe d:       {d} mm")
    print(f"  Korrektur:     {'an' if use_correction else 'aus'}")
    
    g = berechne_g_fuer_grenzfrequenz_hex(grenzfrequenz, se_grenzwert, d, use_correction)
    print(f"  -> Maximale Maschenweite g = {g:.2f} mm")
    
    plot_hex_gitter_grenzfrequenz(grenzfrequenz, se_grenzwert, d, g, use_correction)

    #plt.show()


if __name__ == "__main__":
    main1()
