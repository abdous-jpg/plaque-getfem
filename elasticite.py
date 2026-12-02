# Elasticité linéaire 2D en déformation plane, éléments P1 (GetFEM)
# Plaque [0,30] x [0,10]
# Gauche et droite : u_x = u_y = 0
# Haut : traction uniforme g = (0, -1)
# Deux matériaux : lambda = mu = 4.8 et lambda = mu = 48
#
# Sorties :
#   elasticite_lambda_*.vtu          solution finale (ParaView)
#   anim/lambda_*.pvd + frames       mise en charge 0 -> 1 (bouton Play de ParaView)
#   anim/charge_*.pvd + frames       flèches de la traction g (filtre Glyph)
#   elasticite_animation.mp4 (.gif)  vidéo des deux cas, rendu proche de ParaView
#   elasticite_comparaison.png       image finale des deux cas

import os
import numpy as np
import getfem as gf

gf.util("trace level", 0)

#######################################################################
# 1. Maillage

Lx, Ly = 30.0, 10.0
NX, NY = 30, 10
m = gf.Mesh("regular_simplices",
            np.linspace(0.0, Lx, NX + 1), np.linspace(0.0, Ly, NY + 1))

print("Nombre de noeuds    :", m.nbpts())
print("Nombre d'éléments   :", m.nbcvs())

########################################################################
# 2. Espace éléments finis P1 vectoriel et intégration

mfu = gf.MeshFem(m, 2)
mfu.set_fem(gf.Fem("FEM_PK(2,1)"))
mim = gf.MeshIm(m, gf.Integ("IM_TRIANGLE(4)"))
print("Degrés de liberté   :", mfu.nbdof())

######################################################################
# 3. Régions du bord

P = m.pts()
tol = 1e-8
ids = np.arange(m.nbpts())
pid_left  = ids[np.abs(P[0]) < tol]
pid_right = ids[np.abs(P[0] - Lx) < tol]
pid_top   = ids[np.abs(P[1] - Ly) < tol]

LEFT, RIGHT, TOP = 1, 2, 3
m.set_region(LEFT,  m.faces_from_pid(pid_left))
m.set_region(RIGHT, m.faces_from_pid(pid_right))
m.set_region(TOP,   m.faces_from_pid(pid_top))

G = np.array([0.0, -1.0])          # traction sur le bord haut

#######################################################################
# 4. Résolution (déformation plane explicite)

def resoudre(lam, mu):
    E  = mu * (2*mu + 3*lam) / (mu + lam)
    nu = lam / (2*(mu + lam))

    md = gf.Model("real")
    md.add_fem_variable("u", mfu)
    md.add_initialized_data("E", [E])
    md.add_initialized_data("nu", [nu])
    md.add_isotropic_linearized_elasticity_pstrain_brick(mim, "u", "E", "nu")

    md.add_initialized_data("g", G)
    md.add_source_term_brick(mim, "u", "g", TOP)

    md.add_Dirichlet_condition_with_multipliers(mim, "u", mfu, LEFT)
    md.add_Dirichlet_condition_with_multipliers(mim, "u", mfu, RIGHT)

    md.solve()
    return md.variable("u"), E, nu

#######################################################################
# 5. Exports pour l'animation ParaView (fichiers .pvd)

NFRAMES = 21                       # facteur de charge 0, 0.05, ..., 1

def ecrire_pvd(nom, fichiers, temps):
    with open(nom, "w") as f:
        f.write('<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n<Collection>\n')
        for fic, t in zip(fichiers, temps):
            f.write(f'  <DataSet timestep="{t:.4f}" file="{fic}"/>\n')
        f.write("</Collection>\n</VTKFile>\n")

def ecrire_fleches(nom, pts, vec):
    # Points du bord haut + vecteur traction (format XML .vtp, lisible par le .pvd)
    # A afficher dans ParaView avec le filtre Glyph
    n = len(pts)
    coords = " ".join(f"{p[0]} {p[1]} 0" for p in pts)
    vecs   = " ".join(f"{v[0]} {v[1]} 0" for v in vec)
    with open(nom, "w") as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">\n<PolyData>\n')
        f.write(f'<Piece NumberOfPoints="{n}" NumberOfVerts="{n}" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0">\n')
        f.write('<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">\n')
        f.write(coords + "\n</DataArray></Points>\n")
        f.write('<PointData Vectors="g"><DataArray type="Float32" Name="g" NumberOfComponents="3" format="ascii">\n')
        f.write(vecs + "\n</DataArray></PointData>\n")
        f.write('<Verts><DataArray type="Int32" Name="connectivity" format="ascii">\n')
        f.write(" ".join(str(i) for i in range(n)) + "\n</DataArray>\n")
        f.write('<DataArray type="Int32" Name="offsets" format="ascii">\n')
        f.write(" ".join(str(i + 1) for i in range(n)) + "\n</DataArray></Verts>\n")
        f.write("</Piece>\n</PolyData>\n</VTKFile>\n")

os.makedirs("anim", exist_ok=True)
temps = np.linspace(0.0, 1.0, NFRAMES)
xs_fleches = np.arange(0.0, Lx + 1, 3.0)       # 11 flèches sur le bord haut (tous les 3)
LONG_FLECHE = 3.5                                # longueur des flèches à pleine charge
dofxy = mfu.basic_dof_nodes()[:, 0::2]           # coordonnées des noeuds (ordre des dofs)
j_haut = np.array([np.argmin((dofxy[0] - xf)**2 + (dofxy[1] - Ly)**2) for xf in xs_fleches])

#########################################################################
# 6. Calcul des deux cas

resultats = {}
for lam in (4.8, 48.0):
    mu = lam
    U, E, nu = resoudre(lam, mu)
    resultats[lam] = U
    ux, uy = U[0::2], U[1::2]

    print(f"\nlambda = mu = {lam}   (E = {E:g}, nu = {nu:g})")
    print(f"  max |u_x| = {np.abs(ux).max():.6e}")
    print(f"  min  u_y  = {uy.min():.6e}  (flèche max)")

    # Solution finale
    nom = f"elasticite_lambda_{lam:g}.vtu"
    mfu.export_to_vtu(nom, mfu, U, "Displacement")
    print("  Fichier écrit :", nom)

    # Mise en charge : le problème est linéaire, donc u(t) = t * u
    tag = f"{lam:g}"
    fic_u, fic_g = [], []
    for k, t in enumerate(temps):
        fu = f"lambda_{tag}_{k:03d}.vtu"
        mfu.export_to_vtu(os.path.join("anim", fu), mfu, t * U, "Displacement")
        fic_u.append(fu)

        fg = f"charge_{tag}_{k:03d}.vtp"
        # Flèches posées sur le bord haut déformé : la pointe touche la plaque
        # quand on règle Glyph avec Scale Array = g et Scale Factor = LONG_FLECHE
        Ut = t * U
        pts = np.column_stack([dofxy[0, j_haut] + Ut[2*j_haut],
                               dofxy[1, j_haut] + Ut[2*j_haut + 1] + LONG_FLECHE * t])
        ecrire_fleches(os.path.join("anim", fg), pts, np.tile(t * G, (len(pts), 1)))
        fic_g.append(fg)

    ecrire_pvd(f"anim/lambda_{tag}.pvd", fic_u, temps)
    ecrire_pvd(f"anim/charge_{tag}.pvd", fic_g, temps)
    print(f"  Animation ParaView : anim/lambda_{tag}.pvd et anim/charge_{tag}.pvd")

r = resultats[4.8][1::2].min() / resultats[48.0][1::2].min()
print(f"\nRapport des flèches (4.8 / 48) = {r:.4f}")

#####################################################################
# 7. Vidéo et image (matplotlib), sans ParaView

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib import animation
except ImportError:
    print("matplotlib absent : pas de vidéo")
    raise SystemExit

# Coordonnées des dofs (une paire x,y par noeud) et triangles du maillage
xy = mfu.basic_dof_nodes()[:, 0::2]
cle = {(round(a, 6), round(b, 6)): i for i, (a, b) in enumerate(xy.T)}
pid, idx = m.pid_from_cvid()
noeud_vers_dof = np.array([cle[(round(P[0, p], 6), round(P[1, p], 6))]
                           for p in range(m.nbpts())])
tri = np.array([noeud_vers_dof[pid[idx[c]:idx[c + 1]]] for c in range(m.nbcvs())])

AMPLI = 1.0      # déformation réelle, même échelle pour les deux cas

# Rendu calqué sur la scène ParaView : fond gris-bleu, carte "Cool to Warm",
# une seule échelle de couleur pour les deux plaques, arêtes bleu foncé,
# plaques côte à côte (la 2e décalée de 40 comme le filtre Transform)
FOND = (0.32, 0.34, 0.43)                    # fond par défaut de ParaView 5.11
DECALAGE = 40.0
VMAX = max(np.hypot(U[0::2], U[1::2]).max() for U in resultats.values())

plt.rcParams["text.color"] = "white"
fig = plt.figure(figsize=(16, 9))
fig.patch.set_facecolor(FOND)
ax = fig.add_axes([0.02, 0.17, 0.96, 0.72])
cax = fig.add_axes([0.35, 0.07, 0.30, 0.03])

def dessiner(t):
    ax.clear(); cax.clear()
    ax.set_facecolor(FOND)
    for lam, dx in ((4.8, 0.0), (48.0, DECALAGE)):
        U = t * resultats[lam]
        ux, uy = U[0::2], U[1::2]
        X, Y = xy[0] + AMPLI * ux + dx, xy[1] + AMPLI * uy
        T = mtri.Triangulation(X, Y, tri)
        pc = ax.tripcolor(T, np.hypot(ux, uy), shading="gouraud",
                          cmap="coolwarm", vmin=0, vmax=VMAX)
        ax.triplot(T, lw=0.6, color="#0a0a6e")

        # Flèches de la traction g, posées sur le bord haut déformé
        for xf in xs_fleches:
            j = np.argmin((xy[0] - xf)**2 + (xy[1] - Ly)**2)
            ax.annotate("", xy=(X[j], Y[j]), xytext=(X[j], Y[j] + LONG_FLECHE * t + 1e-9),
                        arrowprops=dict(arrowstyle="-|>", color="#a50f0f", lw=2.2))

        ax.text(dx + Lx / 2, Ly + 6.5, rf"$\lambda = \mu = {lam:g}$".replace(".", "{,}"),
                ha="center", fontsize=22, color="white")

    ax.set_xlim(-3, DECALAGE + Lx + 3)
    ax.set_ylim(-7, Ly + 9)
    ax.set_aspect("equal")
    ax.axis("off")

    cb = fig.colorbar(pc, cax=cax, orientation="horizontal")
    cb.set_label("Displacement Magnitude", color="white", fontsize=14)
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(colors="white", labelsize=12)
    cb.outline.set_edgecolor("white")
    fig.suptitle(f"Mise en charge : {100*t:.0f} % de g", color="white", fontsize=16, y=0.97)

# Image finale d'abord : elle ne dépend pas de ffmpeg
dessiner(1.0)
fig.savefig("elasticite_comparaison.png", dpi=120, facecolor=FOND)
print("Image écrite : elasticite_comparaison.png")

# 0 -> 1 puis pause sur l'état final
frames = list(np.linspace(0, 1, 50)) + [1.0] * 25
anim = animation.FuncAnimation(fig, dessiner, frames=frames)
if animation.writers.is_available("ffmpeg"):
    anim.save("elasticite_animation.mp4", writer=animation.FFMpegWriter(fps=25, bitrate=4000), dpi=120)   # 1920 x 1080
    print("\nVidéo écrite : elasticite_animation.mp4")
else:
    # Pas de ffmpeg : on écrit un GIF à la place (installe ffmpeg pour avoir le MP4)
    anim.save("elasticite_animation.gif", writer=animation.PillowWriter(fps=20), dpi=60)    # 960 x 540
    print("\nffmpeg absent : GIF écrit à la place (elasticite_animation.gif)")
