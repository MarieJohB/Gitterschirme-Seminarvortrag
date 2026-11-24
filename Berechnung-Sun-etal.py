
import numpy as np
import matplotlib.pyplot as plt
import scipy.constants as const

# Lichtgeschwindigkeit
c0 = 299792458  # m/s

# Berechnung der Wellenlänge in mm
# f_GHz kann ein einzelner Wert oder ein NumPy-Array sein
f_GHz = np.linspace(0.01, 16, 2000)
lambda_mm = c0 / (f_GHz * 1e9) * 1e3
omega = 2*np.pi*f_GHz*1e9
mu0 = 4*np.pi*10**-7 # magnetische Feldkonstante
eta0 = 120*np.pi # Freifeldwellenwiderstand


def einzelgitter(w, d):

    wEff = w - 0.95 * d
    gitterfaktor = -np.log(-np.expm1(-np.pi * d / wEff))
    z = 1j * (wEff / lambda_mm) * gitterfaktor
    T = 2 * z / (1 + 2 * z)
    SE = -20 * np.log10(np.abs(T))
    gamma = (1 - z) / (1 + z)


    return SE, gamma


def einzelgitter1(w, d):

    w = np.asarray(w) * 1e-3
    d = np.asarray(d) * 1e-3

    # Gl. (5): effektive Gitterweite
    wEff = w - 0.95 * d

    # Gl. (4): Flaecheninduktivitaet
    Ls = mu0 * wEff / (2 * np.pi) * (-np.log(1/(1 - np.exp(-np.pi * d / wEff))))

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
    M = 20 * np.log10(np.abs(1 - gamma1 * gamma2 * np.exp(-1j * phase)))  # Gl. (13)
    SE = SE1 + SE2 + M  # Gl. (12)

    return SE


def doppelgitter1(w1, d1, w2, d2, abstand):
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
    SE1, gamma1 = einzelgitter1(w1, d1)
    SE2, gamma2 = einzelgitter1(w2, d2)

    phase = 4 * np.pi * abstand / lambda_mm
    M = 20 * np.log10(np.abs(1 - gamma1 * gamma2 * np.exp(-1j * phase)))  # Gl. (13)
    SE = SE1 + SE2 + M  # Gl. (12)

    return SE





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

# Einzelgitter fein
SE_fein1, gamma_fein1 = einzelgitter1(w_fein, d_fein)
# Einzelgitter grob
SE_grob1, gamma_grob1 = einzelgitter1(w_grob, d_grob)
# Einzelgitter punktverschweißt
SE_punkt1, gamma_punkt1 = einzelgitter1(w_punkt, d_punkt)
# Doppelgitter fein (2 identische Gitter)
SE_doppel_fein1 = doppelgitter1(w_fein, d_fein, w_fein, d_fein,abstand)
# Doppelgitter grob (2 identische Gitter)
SE_doppel_grob1 = doppelgitter1(w_grob, d_grob, w_grob, d_grob, abstand)


###################
# Plots erstellen #
###################

plt.figure(figsize=(12, 7))

# # Doppelgitter fein
# plt.plot( f_GHz, SE_doppel_fein,   color='blue',    linestyle='-',    linewidth=2,    label='Doppelgitter fein')
# # Einzelgitter fein
# plt.plot(    f_GHz, SE_fein,    color='red',    linestyle='--',    linewidth=2,    label='Einzelgitter fein')
# # Einzelgitter punktverschweißt
# plt.plot(    f_GHz, SE_punkt,    color='gold',    linestyle='--',    linewidth=2,    label='Einzelgitter punktverschweißt')
# # Einzelgitter grob
# plt.plot(    f_GHz, SE_grob,    color='purple',    linestyle='--',    linewidth=2,    label='Einzelgitter grob')
# # Doppelgitter grob
# plt.plot(    f_GHz, SE_doppel_grob,    color='green',    linestyle='-',    linewidth=2,    label='Doppelgitter grob')

# Doppelgitter fein
plt.plot( f_GHz, SE_doppel_fein1,   color='blue',    linestyle='-',    linewidth=2,    label='Doppelgitter fein 1')
# Einzelgitter fein
plt.plot(    f_GHz, SE_fein1,    color='red',    linestyle='--',    linewidth=2,    label='Einzelgitter fein 1')
# Einzelgitter punktverschweißt
plt.plot(    f_GHz, SE_punkt1,    color='gold',    linestyle='--',    linewidth=2,    label='Einzelgitter punktverschweißt 1')
# Einzelgitter grob
plt.plot(    f_GHz, SE_grob1,    color='purple',    linestyle='--',    linewidth=2,    label='Einzelgitter grob 1')
# Doppelgitter grob
plt.plot(    f_GHz, SE_doppel_grob1,    color='green',    linestyle='-',    linewidth=2,    label='Doppelgitter grob 1')


plt.xlabel('Frequenz (GHz)', fontsize=12)
plt.ylabel('Schirmdämpfung SE (dB)', fontsize=12)
plt.title(    'Vergleich der Schirmdämpfung verschiedener Gitterkonfigurationen',    fontsize=14)
plt.xlim(1.5, 4.5)
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.legend(fontsize=10, loc='best')
plt.tight_layout()
plt.show()



###############
# TEST
##############

plt.figure(figsize=(12, 7))

# Doppelgitter 1

SE_1 = doppelgitter1(1, 1*0.2, 1, 1*0.2, 5)
plt.plot( f_GHz, SE_1,   color='blue',    linestyle='-',    linewidth=2,    label='Doppelgitter d/w = 0.2')

SE_2 = doppelgitter1(1, 1*0.1, 1, 1*0.2, 5)
plt.plot( f_GHz, SE_2,   color='red',    linestyle='-',    linewidth=2,    label='Doppelgitter d/w = 0.1 and d/w = 0.2')

SE_3 = doppelgitter1(1, 1*0.1, 1, 1*0.1, 5)
plt.plot( f_GHz, SE_3,   color='green',    linestyle='-',    linewidth=2,    label='Doppelgitter d/w = 0.1')



plt.xlabel('Frequenz (GHz)', fontsize=12)
plt.ylabel('Schirmdämpfung SE (dB)', fontsize=12)
plt.title(    'Vergleich mit Paper',    fontsize=14)
plt.xlim(0.01, 16)
plt.grid(True, which='both', linestyle=':', alpha=0.7)
plt.legend(fontsize=10, loc='best')
plt.tight_layout()
plt.show()




# --- Konstante Referenzwerte ----------------------------------
w_ref = 5.0      # konstante Maschenweite, wenn d variiert wird [mm]
d_ref = 0.5      # konstanter Drahtdurchmesser, wenn w variiert wird [mm]

# --- Varierende Bereiche (je 8 Werte) -------------------------
w_list = np.linspace(1.0, 10.0, 10)   # w von 1 bis 10 mm, 8 Werte
d_list = np.linspace(0.1, 1.0, 10)    # d von 0.1 bis 1 mm, 8 Werte

# --- Plot 1: w variiert, d konstant ---
fig, ax = plt.subplots(figsize=(8, 5))
for w in w_list:
    SE_vals, _ = einzelgitter(w, d_ref)
    ax.plot(f_GHz, np.asarray(SE_vals), label=f"w = {w:.1f} mm")

ax.set_xlabel("Frequenz f [GHz]")
ax.set_ylabel("Dämpfung SE")
ax.set_title(f"SE über Frequenz (d = {d_ref} mm konstant)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()

# --- Plot 2: d variiert, w konstant ---
fig, ax = plt.subplots(figsize=(8, 5))
for d in d_list:
    SE_vals, _ = einzelgitter(w_ref, d)
    ax.plot(f_GHz, np.asarray(SE_vals), label=f"d = {d:.2f} mm")

ax.set_xlabel("Frequenz f [GHz]")
ax.set_ylabel("Dämpfung SE")
ax.set_title(f"SE über Frequenz (w = {w_ref} mm konstant)")
ax.grid(True, alpha=0.3)
ax.legend()
plt.show()


