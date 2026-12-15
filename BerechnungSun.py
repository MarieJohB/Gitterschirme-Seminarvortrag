
import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as const
from scipy.signal import find_peaks

# Lichtgeschwindigkeit
c0 = 299792458  # m/s

# Berechnung der Wellenlänge in mm
# f_GHz kann ein einzelner Wert oder ein NumPy-Array sein
f_GHz = np.linspace(0.001, 30, 200000)
#f_GHz = np.linspace(1.5, 4.5, 20000)
lambda_m = c0 / (f_GHz * 1e9)
lambda_mm = c0 / (f_GHz * 1e9) * 1e3
omega = 2*np.pi*f_GHz*1e9
mu0 = 4*np.pi*10**-7 # magnetische Feldkonstante
eta0 = 120*np.pi # Freifeldwellenwiderstand


def einzelgitter(w, d):

    w = np.asarray(w) * 1e-3
    d = np.asarray(d) * 1e-3

    # Gl. (5): effektive Gitterweite
    wEff = w - 0.95 * d

    # Gl. (4): Flaecheninduktivitaet
    Ls = mu0 * wEff / (2 * np.pi) * (np.log(1/(1 - np.exp(-np.pi * d / wEff))))

    # Gl. (2a): normierte Impedanz  z = j * omega * Ls / eta0
    omega = 2 * np.pi * f_GHz*1e9
    z = 1j * omega * Ls / eta0

    # Gl. (1): Transmission (senkrechter Einfall)
    T = 2 * z / (1 + 2 * z)

    # Gl. (3): Schirmdaempfung
    SE = -20 * np.log10(np.abs(T))

    # Gl. (13): Impedanzfaktor
    gamma = (1 - z) / (1 + z)

    return SE, gamma


def einzelgitter_berechnung(w, d):
    """
    Berechnet SE und Gamma für ein Einzelgitter.
    
    Parameter:
        w : Maschenweite in mm
        d : Drahtdurchmesser in mm
    
    Rueckgabe:
        SE  : Schirmdaempfung in dB
        gamma : Impedanzfaktor
    """
    w_m = np.asarray(w) * 1e-3
    d_m = np.asarray(d) * 1e-3
    
    # Effektive Gitterweite (Gl. 5)
    wEff = w_m - 0.95 * d_m
    
    # Flächeninduktivität (Gl. 4)
    Ls = mu0 * wEff / (2 * np.pi) * (np.log(1/(1 - np.exp(-np.pi * d_m / wEff))))
    
    # Impedanz (Gl. 2a)
    z = 1j * omega * Ls / eta0
    
    # Transmission (Gl. 1)
    T = 2 * z / (1 + 2 * z)
    
    # Schirmdämpfung (Gl. 3)
    SE = -20 * np.log10(np.abs(T))
    
    # Impedanzfaktor (Gl. 13)
    gamma = (1 - z) / (1 + z)
    
    return SE, gamma


def berechne_w_fuer_grenzfrequenz(grenzfrequenz_GHz, se_grenzwert_dB, d_mm):
    """
    Berechnet die maximale Maschenweite w fuer ein Einzelgitter, so dass
    die Shielding Effectiveness bei der Grenzfrequenz den angegebenen Grenzwert erreicht.
    
    Parameter:
        grenzfrequenz_GHz : Frequenz, bei der SE = se_grenzwert_dB betragen soll (in GHz)
        se_grenzwert_dB   : Gewuenschter SE-Grenzwert (in dB)
        d_mm              : Drahtdurchmesser (in mm)
    
    Rueckgabe:
        w_mm : Maximale Maschenweite in mm
    """
    from scipy.optimize import fsolve
    
    def optimierungsfunktion(w):
        """Suchfunktion: SE(f_grenz, w, d) - se_grenzwert_dB = 0"""
        try:
            se, _ = einzelgitter_berechnung(w, d_mm)
            # Interpoliere SE bei der Grenzfrequenz
            idx = np.argmin(np.abs(f_GHz - grenzfrequenz_GHz))
            return se[idx] - se_grenzwert_dB
        except:
            return 1e6  # Großer Wert fuer ungultige Eingabe
    
    # Startwert fuer w (etwas kleiner als d)
    w_start = d_mm * 2
    
    # Loesung finden
    w_loesung = fsolve(optimierungsfunktion, w_start)[0]
    
    # Sicherstellen, dass w > d ist (physikalisch sinnvoll)
    if w_loesung <= d_mm:
        w_loesung = d_mm * 1.1
    
    return w_loesung


def plot_einzelgitter_grenzfrequenz(grenzfrequenz_GHz, se_grenzwert_dB, d_mm, w_mm=None):
    """
    Plottet die Shielding Effectiveness eines Einzelgitters mit
    Grenzfrequenz, Grenzwert und Steigungsdreieck.
    
    Parameter:
        grenzfrequenz_GHz : Frequenz, bei der SE = se_grenzwert_dB (in GHz)
        se_grenzwert_dB   : Gewuenschter SE-Grenzwert (in dB)
        d_mm              : Drahtdurchmesser (in mm)
        w_mm              : Maschenweite (in mm). Wenn None, wird w berechnet.
    """
    # Wenn w nicht angegeben ist, berechne es
    if w_mm is None:
        w_mm = berechne_w_fuer_grenzfrequenz(grenzfrequenz_GHz, se_grenzwert_dB, d_mm)
    
    # SE berechnen
    se, gamma = einzelgitter_berechnung(w_mm, d_mm)
    
    # Plot erstellen
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # SE-Verlauf plotten
    ax.semilogx(f_GHz, se, 'b-', lw=2, label=f'Einzelgitter (w={w_mm:.2f} mm, d={d_mm:.2f} mm)')
    
    # Grenzfrequenz und Grenzwert einzeichnen
    ax.axvline(grenzfrequenz_GHz, color='black', linestyle='-.', alpha=0.7,
               label=f'Grenzfrequenz f_g = {grenzfrequenz_GHz:.2f} GHz')
    ax.axhline(se_grenzwert_dB, color='black', linestyle='--', alpha=0.7,
               label=f'Grenzwert SE = {se_grenzwert_dB} dB')
    
    # Markierungspunkt an der Grenzfrequenz
    idx_grenz = np.argmin(np.abs(f_GHz - grenzfrequenz_GHz))
    ax.scatter([grenzfrequenz_GHz], [se[idx_grenz]], color='red', s=100, zorder=5)
    
    # Steigungsdreieck einzeichnen (20 dB pro Dekade) - grau gestrichelt
    # Von 10^-2 GHz bis 10^-1 GHz
    f_start = 1e-2  # 0.01 GHz
    f_end = 1e-1    # 0.1 GHz
    
    # SE-Werte an den Endpunkten interpolieren
    idx_start = np.argmin(np.abs(f_GHz - f_start))
    idx_end = np.argmin(np.abs(f_GHz - f_end))
    
    se_start = np.interp(f_start, f_GHz, se)
    se_end = np.interp(f_end, f_GHz, se)
    
    # Paralleler Abfall um -20 dB (für eine Dekade)
    se_end_parallel = se_start - 20
    
    # Dreieckslinien gestrichelt
    # Grundlinie (Frequenzachse)
    ax.plot([f_start, f_end], [se_start, se_start], 'black', linestyle='--', lw=1.5, alpha=0.8)
    # Senkrechter Abfall um -20 dB
    ax.plot([f_end, f_end], [se_start, se_end_parallel], 'black', linestyle='--', lw=1.5, alpha=0.8)
    # Diagonale zur actual SE-Kurve
    ax.plot([f_start, f_end], [se_start, se_end_parallel], 'black', linestyle=':', lw=1, alpha=0.6)
    
    # Text für das Steigungsdreieck
    f_mid = f_end
    se_mid = se_start - 10
    ax.text(f_mid, se_mid, '20 dB', fontsize=14, color='black', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))
    
    # Achsenbeschriftung
    ax.set_xlabel('Frequenz f [GHz]', fontsize=16)
    ax.set_ylabel('Schirmdämpfung SE [dB]', fontsize=16)
    ax.set_title(f'Einzelgitter: Grenzfrequenzanalyse (d={d_mm} mm, w={w_mm:.2f} mm)', fontsize=16)
    
    # Grid und Legende
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16, loc='lower left')
    
    # Achsenlimits
    ax.set_xlim(f_GHz[0], f_GHz[-1])
    ax.set_ylim(0, max(se.max(), se_grenzwert_dB) + 10)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.tight_layout()
    plt.show()




def doppelgitter(w1, d1, w2, d2, abstand):
    """
    Berechnet die Schirmdaempfung eines Doppelgitters.

    Parameter:
        w1, d1      : Maschenweite und Drahtdurchmesser Gitter 1 [mm]
        w2, d2      : Maschenweite und Drahtdurchmesser Gitter 2 [mm]
        abstand     : Abstand zwischen den Gittern [mm]
        lambda_mm   : Wellenlaenge in mm

    Rueckgabe:
        SE          : Gesamte Schirmdaempfung in dB
    """
    # Gitter 1 und Gitter 2 berechnen
    SE1, gamma1 = einzelgitter(w1, d1)
    SE2, gamma2 = einzelgitter(w2, d2)

    phase = 4 * np.pi * abstand / lambda_mm
    M = 20 * np.log10(np.abs(1 - gamma1 * gamma2 * np.exp(-1j * phase)))
    SE = SE1 + SE2 + M

    return SE


def einzelgitter_gonschorek(w, d):

    h = w*1e-3 # in m
    R = (d/2)*1e-3 # in m
    kappa = 10 * 10**6 # Leitfaehigkeit
    abstand = 1

    SE = np.zeros(len(lambda_m))

    for i in range(len(lambda_m)):
        if np.any(h < lambda_m[i]/100):

            t_aqw = (2*np.pi*(R**2))/h
            R_S = 1/(kappa*t_aqw)
            SE[i] = 20*np.log((188.6*2*np.pi*abstand)/(R_S * lambda_m[i]))

        elif np.any( h > lambda_m[i]/2):

            SE[i] = 0

        else:
            f = (c0/lambda_m[i]) /1e9
            print("Frequenz in GHz: ", f)
            SE[i] = 20 * np.log((lambda_m[i] / 2) / h)

    return SE


def main():
    d_test = 1
    w_test = 50
    SE_buch = einzelgitter_gonschorek(w_test, d_test)

    plt.semilogx( f_GHz, SE_buch,   color='green',    linestyle='-',    linewidth=2,    label='Vergleich mit Buch')

    plt.xlabel('Frequenz (GHz)', fontsize=16)
    plt.ylabel('Schirmdämpfung SE (dB)', fontsize=16)
    plt.title(    'Vergleich mit Buch',    fontsize=18)
    plt.xlim(min(f_GHz), max(f_GHz))
    plt.grid(True, which='both', linestyle=':', alpha=0.7)
    plt.legend(fontsize=14, loc='best')
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.tight_layout()
    plt.show()


    # ###################
    #  Gitterparameter  #
    # ###################

    # Gitter fein
    w = 1.29       # Maschenweite in mm
    d = 0.3        # Drahtdurchmesser in mm

    # Abstand zwischen den Gittern bei Doppelgitter
    l= 5.0       # in mm



    # #########################
    #  Vergleich zur Messsung #
    # #########################

    # Gitter fein
    w_fein = 1.29       # Maschenweite in mm
    d_fein = 0.3        # Drahtdurchmesser in mm

    # Gitter grob (Problemsieb)
    w_grob = 2.0        # Maschenweite in mm
    d_grob = 0.5        # Drahtdurchmesser in mm

    # Punktverschweißtes Gitter
    w_punkt = 6.0       # Maschenweite in mm
    d_punkt = 0.5       # Drahtdurchmesser in mm

    # Abstand zwischen den Gittern
    abstand = 5.0       # 0,5 cm = 5 mm


    # Einzelgitter fein
    SE_fein, gamma_fein = einzelgitter(w_fein, d_fein)
    # Einzelgitter grob
    SE_grob, gamma_grob = einzelgitter(w_grob, d_grob)
    # Einzelgitter punktverschweißt
    SE_punkt, gamma_punkt = einzelgitter(w_punkt, d_punkt)
    # Doppelgitter fein (2 identische Gitter)
    SE_doppel_fein = doppelgitter(w_fein, d_fein, w_fein, d_fein,abstand)
    # Doppelgitter grob (2 identische Gitter)
    SE_doppel_grob = doppelgitter(w_grob, d_grob, w_grob, d_grob, abstand)

    ###################
    # Plots erstellen #
    ###################

    plt.figure(figsize=(12, 7))

    # Einzelgitter fein
    plt.plot(    f_GHz, SE_fein,    color='red',    linestyle='--',    linewidth=2,    label='Einzelgitter fein')
    # Doppelgitter fein
    plt.plot( f_GHz, SE_doppel_fein,   color='blue',    linestyle='-',    linewidth=2,    label='Doppelgitter fein')
    # Einzelgitter punktverschweißt
    plt.plot(    f_GHz, SE_punkt,    color='gold',    linestyle='--',    linewidth=2,    label='Einzelgitter punktverschweißt')
    # Einzelgitter grob
    plt.plot(    f_GHz, SE_grob,    color='purple',    linestyle='--',    linewidth=2,    label='Einzelgitter grob')
    # Doppelgitter grob
    plt.plot(    f_GHz, SE_doppel_grob,    color='green',    linestyle='-',    linewidth=2,    label='Doppelgitter grob')


    plt.xlabel('Frequenz (GHz)', fontsize=16)
    plt.ylabel('Schirmdämpfung SE (dB)', fontsize=16)
    plt.title(    'Vergleich der Schirmdämpfung verschiedener Gitterkonfigurationen',    fontsize=18)
    plt.xlim(min(f_GHz), max(f_GHz))
    plt.ylim(0, 120)
    plt.grid(True, which='both', linestyle=':', alpha=0.7)
    plt.legend(fontsize=16, loc='best')
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.tight_layout()
    plt.show()



    ###############
    # TEST
    ##############

    plt.figure(figsize=(12, 7))

    # Doppelgitter 1

    SE_1 = doppelgitter(1, 1*0.2, 1, 1*0.2, 5)
    plt.semilogx( f_GHz, SE_1,   color='blue',    linestyle='-',    linewidth=2,    label='Doppelgitter d/w = 0.2')

    SE_2 = doppelgitter(1, 1*0.1, 1, 1*0.2, 5)
    plt.semilogx( f_GHz, SE_2,   color='red',    linestyle='-',    linewidth=2,    label='Doppelgitter d/w = 0.1 and d/w = 0.2')

    SE_3 = doppelgitter(1, 1*0.1, 1, 1*0.1, 5)
    plt.semilogx( f_GHz, SE_3,   color='green',    linestyle='-',    linewidth=2,    label='Doppelgitter d/w = 0.1')



    plt.xlabel('Frequenz (GHz)', fontsize=16)
    plt.ylabel('Schirmdämpfung SE (dB)', fontsize=16)
    plt.title(    'Vergleich mit Paper',    fontsize=16)
    plt.xlim(min(f_GHz), max(f_GHz))
    plt.grid(True, which='both', linestyle=':', alpha=0.7)
    plt.legend(fontsize=16, loc='best')
    plt.tight_layout()
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()



    #################################
    # Parameter Studie Einzelgitter #
    #################################

    # --- Konstante Referenzwerte ----------------------------------
    w_ref = 5.0      # konstante Maschenweite, wenn d variiert wird [mm]
    d_ref = 0.5      # konstanter Drahtdurchmesser, wenn w variiert wird [mm]

    # --- Varierende Bereiche (je 4 Werte) -------------------------
    w_list = np.linspace(1.0, 10.0, 4)   # w von 1 bis 10 mm
    d_list = np.linspace(0.1, 1.0, 4)    # d von 0.1 bis 1 mm

    # --- Plot 1: w variiert, d konstant ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for w in w_list:
        SE_vals, _ = einzelgitter(w, d_ref)
        ax.semilogx(f_GHz, np.asarray(SE_vals), label=f"w = {w:.1f} mm")

    ax.set_xlabel("Frequenz f [GHz]", fontsize=16)
    ax.set_ylabel("Dämpfung SE [dB]", fontsize=16)
    ax.set_title(f"Einzelgitter, Variation Maschenweite (d = {d_ref} mm konstant)", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()

    # --- Plot 2: d variiert, w konstant ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for d in d_list:
        SE_vals, _ = einzelgitter(w_ref, d)
        ax.semilogx(f_GHz, np.asarray(SE_vals), label=f"d = {d:.2f} mm")

    ax.set_xlabel("Frequenz f [GHz]", fontsize=16)
    ax.set_ylabel("Dämpfung SE [dB]", fontsize=16)
    ax.set_title(f"Einzelgitter, Variation Drahtdurchmesser (w = {w_ref} mm konstant)", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()





    #################################
    # Parameter Studie Doppelgitter #
    #################################

    # --- Konstante Referenzwerte ----------------------------------
    w1_ref = 2.0      # konstante Maschenweite, wenn d variiert wird [mm]
    d1_ref = 0.5      # konstanter Drahtdurchmesser, wenn w variiert wird [mm]
    abstand_ref = 5

    # --- Varierende Bereiche (je 4 Werte) -------------------------
    w_list = np.linspace(1.0, 15.0, 4)
    d_list = np.linspace(0.1, 1.5, 4)
    abstand_list = np.linspace(10, 40, 4)
    scale_list = np.linspace(0.1, 1, 4)

    # --- Plot 1: w und d konstant, abstand variiert ---
    fig, ax = plt.subplots(figsize=(8, 5))
    for abstand in abstand_list:
        SE_vals = doppelgitter(w_ref, d_ref, w_ref, d_ref, abstand)
        line = ax.semilogx(f_GHz, np.asarray(SE_vals), label=f"Abstand = {abstand:.1f} mm")
        
        # Tiefpunkte finden - alle Graphen
        neg_SE = -np.asarray(SE_vals)
        peaks, _ = find_peaks(neg_SE, prominence=5)
        # Alle Tiefpunkte anzeigen
        if len(peaks) > 0:
            for i, idx in enumerate(peaks):
                # Abwechselnde x-Position für bessere Lesbarkeit
                y_offset = -20
                x_offset = 0 if i % 2 == 0 else -10
                ax.scatter(f_GHz[idx], SE_vals[idx], color=line[0].get_color(), zorder=5, s=50)
                ax.annotate(f"{f_GHz[idx]:.2f}",
                            xy=(f_GHz[idx], SE_vals[idx]),
                            xytext=(x_offset, y_offset), textcoords='offset points',
                            fontsize=13, color=line[0].get_color(),
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.set_xlabel("Frequenz f [GHz]", fontsize=16)
    ax.set_ylabel("Dämpfung SE [dB]", fontsize=16)
    ax.set_title(f"Doppelgitter, Variation Abstand (d = {d_ref} mm, w = {w_ref} mm)", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()


    # --- Plot 2: d variiert, w konstant ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Sammle alle Tiefpunkte und deren Frequenzen
    all_peaks = []  # Liste von (f_GHz, SE_dB, color, label)
    
    for j, d in enumerate(d_list):
        SE_vals = doppelgitter(w_ref, d, w_ref, d, abstand_ref)
        line = ax.semilogx(f_GHz, np.asarray(SE_vals), label=f"d = {d:.2f} mm")
        color = line[0].get_color()

        # Tiefpunkte finden
        neg_SE = -np.asarray(SE_vals)
        peaks, _ = find_peaks(neg_SE, prominence=5)
        
        for idx in peaks:
            fx = f_GHz[idx]
            fy = SE_vals[idx]
            all_peaks.append((fx, fy, color, f"d={d:.2f}"))

    # Sortiere nach Frequenz (ascending)
    all_peaks.sort(key=lambda x: x[0])
    
    # Y-Position: 5 dB unter dem niedrigsten Tiefpunkt
    if all_peaks:
        min_se = min(p[1] for p in all_peaks)
        base_y = min_se - 3  # Datenkoordinate
        
        # X-Position: logarithmischer Abstand
        # Bei logarithmischer Achse ist gleicher Abstand in log-Frequenz = gleicher Faktor
        # log der Frequenz für den Abstand
        if len(all_peaks) > 1:
            log_freqs = [np.log10(p[0]) for p in all_peaks]
            min_log_f = min(log_freqs)
            max_log_f = max(log_freqs)
            # Abstand pro Marker im log-Space
            log_spacing = (max_log_f - min_log_f) / (len(all_peaks) - 1) if len(all_peaks) > 1 else 0.1
        
        for i, (fx, fy, color, label) in enumerate(all_peaks):
            # Berechne positionierte X-Koordinate mit Abstand
            if len(all_peaks) > 1:
                log_fx = np.log10(fx)
                # Zentriere die Marker
                x_pos = 10 ** (log_fx + (i - len(all_peaks)//2) * 0.05)
            else:
                x_pos = fx
            
            y_pos = base_y
            
            ax.scatter(fx, fy, color=color, zorder=5, s=50)
            ax.annotate(f"{fx:.2f}",
                        xy=(fx, fy),
                        xytext=(x_pos, y_pos), textcoords='data',
                        fontsize=13, color=color,
                        ha='center', va='top',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.set_xlabel("Frequenz f [GHz]", fontsize=16)
    ax.set_ylabel("Dämpfung SE [dB]", fontsize=16)
    ax.set_title(f"Doppelgitter Variation Drahtdurchmesser, (Abstand = {abstand_ref} mm, w = {w_ref} mm)", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()


    # --- Plot 3: w variiert, d konstant ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    all_peaks = []
    
    for j, w in enumerate(w_list):
        SE_vals = doppelgitter(w, d_ref, w, d_ref, abstand_ref)
        line = ax.semilogx(f_GHz, np.asarray(SE_vals), label=f"w = {w:.2f} mm")
        color = line[0].get_color()

        neg_SE = -np.asarray(SE_vals)
        peaks, _ = find_peaks(neg_SE, prominence=5)
        
        for idx in peaks:
            fx = f_GHz[idx]
            fy = SE_vals[idx]
            all_peaks.append((fx, fy, color, f"w={w:.2f}"))

    all_peaks.sort(key=lambda x: x[0])
    
    if all_peaks:
        min_se = min(p[1] for p in all_peaks)
        base_y = min_se - 3
        
        if len(all_peaks) > 1:
            log_freqs = [np.log10(p[0]) for p in all_peaks]
            log_spacing = (max(log_freqs) - min(log_freqs)) / (len(all_peaks) - 1) if len(all_peaks) > 1 else 0.1
        
        for i, (fx, fy, color, label) in enumerate(all_peaks):
            if len(all_peaks) > 1:
                log_fx = np.log10(fx)
                x_pos = 10 ** (log_fx + (i - len(all_peaks)//2) * 0.05)
            else:
                x_pos = fx
            
            y_pos = base_y
            
            ax.scatter(fx, fy, color=color, zorder=5, s=50)
            ax.annotate(f"{fx:.2f}",
                        xy=(fx, fy),
                        xytext=(x_pos, y_pos), textcoords='data',
                        fontsize=13, color=color,
                        ha='center', va='top',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.set_xlabel("Frequenz f [GHz]", fontsize=16)
    ax.set_ylabel("Dämpfung SE [dB]", fontsize=16)
    ax.set_title(f"Doppelgitter Variation Maschenweite (Abstand = {abstand_ref} mm, d = {d_ref} mm)", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()


    # --- Plot 4: w und d variiert, abstand konstant ---
    fig, ax = plt.subplots(figsize=(8, 5))
    
    all_peaks = []
    
    for j, scale in enumerate(scale_list):
        SE_vals = doppelgitter(w_ref, d_ref, scale*w_ref, scale*d_ref, abstand_ref)
        line = ax.semilogx(f_GHz, np.asarray(SE_vals), label=f"scale = {scale:.2f}")
        color = line[0].get_color()

        neg_SE = -np.asarray(SE_vals)
        peaks, _ = find_peaks(neg_SE, prominence=5)
        
        for idx in peaks:
            fx = f_GHz[idx]
            fy = SE_vals[idx]
            all_peaks.append((fx, fy, color, f"scale={scale:.2f}"))

    all_peaks.sort(key=lambda x: x[0])
    
    if all_peaks:
        min_se = min(p[1] for p in all_peaks)
        base_y = min_se - 3
        
        if len(all_peaks) > 1:
            log_freqs = [np.log10(p[0]) for p in all_peaks]
            log_spacing = (max(log_freqs) - min(log_freqs)) / (len(all_peaks) - 1) if len(all_peaks) > 1 else 0.1
        
        for i, (fx, fy, color, label) in enumerate(all_peaks):
            if len(all_peaks) > 1:
                log_fx = np.log10(fx)
                x_pos = 10 ** (log_fx + (i - len(all_peaks)//2) * 0.05)
            else:
                x_pos = fx
            
            y_pos = base_y
            
            ax.scatter(fx, fy, color=color, zorder=5, s=50)
            ax.annotate(f"{fx:.2f}",
                        xy=(fx, fy),
                        xytext=(x_pos, y_pos), textcoords='data',
                        fontsize=13, color=color,
                        ha='center', va='top',
                        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

    ax.set_xlabel("Frequenz f [GHz]", fontsize=16)
    ax.set_ylabel("Dämpfung SE [dB]", fontsize=16)
    ax.set_title(f"Doppelgitter Variation Skalierung des zweiten Gitters (Abstand = {abstand_ref} mm, d1 = {d_ref} mm, w1 = {w_ref} mm)", fontsize=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=16)
    plt.tick_params(axis='x', labelsize=14)
    plt.tick_params(axis='y', labelsize=14)
    plt.show()


# Beispielaufruf für die Einzelgitter Grenzfrequenzanalyse
if __name__ == "__main__":
    # Beispiel: Grenzfrequenz = 10 GHz, SE-Grenzwert = 60 dB, d = 0.3 mm
    grenzfrequenz = 10.0   # GHz
    se_grenzwert = 60      # dB
    d = 0.3                # mm
    
    print(f"Berechne Einzelgitter für:")
    print(f"  Grenzfrequenz: {grenzfrequenz} GHz")
    print(f"  SE-Grenzwert:  {se_grenzwert} dB")
    print(f"  Drahtdurchmesser: {d} mm")
    
    w = berechne_w_fuer_grenzfrequenz(grenzfrequenz, se_grenzwert, d)
    print(f"  -> Maximale Maschenweite w = {w:.2f} mm")
    
    plot_einzelgitter_grenzfrequenz(grenzfrequenz, se_grenzwert, d, w)

    main()
