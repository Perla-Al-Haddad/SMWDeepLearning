import stable_retro as retro
import cv2
import time
import gzip
import os
import sys
import shutil
import ctypes
import glob
from collections import deque

# 1. Lecture matérielle directe du clavier via X11 (0 latence, détection exacte appui/relâchement)
class X11Keyboard:
    def __init__(self):
        self.x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.display = self.x11.XOpenDisplay(None)
        if not self.display:
            raise RuntimeError("Impossible de se connecter au serveur X11.")

        self.x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        self.x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        self.x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ubyte)]

        self.keymap = (ctypes.c_ubyte * 32)()
        self.prev_state = {}

        # Codes KeySym X11 standards
        keysyms = {
            "LEFT":    0xFF51,
            "UP":      0xFF52,
            "RIGHT":   0xFF53,
            "DOWN":    0xFF54,
            "SPACE":   0x0020,
            "SHIFT_L": 0xFFE1,
            "SHIFT_R": 0xFFE2,
            "Z":       0x007A,
            "S":       0x0073,
            "R":       0x0072,
            "A":       0x0061,
            "M":       0x006D,
            "0":       0x0030,
            "Q":       0x0071,
            "ESC":     0xFF1B,
            "N":       0x006E,
            "P":       0x0070,
        }
        self.keycodes = {k: self.x11.XKeysymToKeycode(self.display, v) for k, v in keysyms.items()}
        for k in self.keycodes:
            self.prev_state[k] = False

    def update(self):
        for k in self.keycodes:
            self.prev_state[k] = self.is_pressed(k)
        self.x11.XQueryKeymap(self.display, self.keymap)

    def is_pressed(self, name):
        kc = self.keycodes.get(name, 0)
        if kc == 0:
            return False
        return bool(self.keymap[kc >> 3] & (1 << (kc & 7)))

    def just_pressed(self, name):
        return self.is_pressed(name) and not self.prev_state.get(name, False)

    def close(self):
        if self.display:
            self.x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
            self.x11.XCloseDisplay(self.display)
            self.display = None


# 2. Configuration des répertoires de sauvegarde (.venv + dossier local)
VENV_DATA_DIR = os.path.join(
    os.path.dirname(retro.__file__), "data", "stable", "SuperMarioWorld-Snes-v0"
)
LOCAL_STATES_DIR = "custom_states"
os.makedirs(LOCAL_STATES_DIR, exist_ok=True)

saved_states_list = []

def get_next_ckpt_index(level_name):
    idx = 1
    while True:
        name = f"{level_name}_ckpt{idx:02d}.state"
        local_path = os.path.join(LOCAL_STATES_DIR, name)
        venv_path = os.path.join(VENV_DATA_DIR, name)
        if not os.path.exists(local_path) and not os.path.exists(venv_path):
            return idx
        idx += 1

def save_checkpoint(env, level_name):
    idx = get_next_ckpt_index(level_name)
    state_name = f"{level_name}_ckpt{idx:02d}"
    filename = f"{state_name}.state"

    local_path = os.path.join(LOCAL_STATES_DIR, filename)
    venv_path = os.path.join(VENV_DATA_DIR, filename)

    state_bytes = env.em.get_state()

    with gzip.open(local_path, "wb") as f:
        f.write(state_bytes)

    shutil.copy2(local_path, venv_path)

    saved_states_list.append(state_name)
    print(f"[OK] Sauvegardé et copié dans .venv : {filename}")
    return state_name


# 3. Initialisation du niveau
print("=====================================================")
print("Niveaux de base : YoshiIsland1, YoshiIsland2, DonutPlains1...")
print("Ou un dossier de states custom : states/custom_states_donutPlains1")
state_input = input("Nom du niveau ou dossier (Entrée = YoshiIsland1) : ").strip()

custom_files = []
custom_idx = 0

if state_input and os.path.isdir(state_input):
    custom_files = sorted(glob.glob(os.path.join(state_input, "*.state")))
    if not custom_files:
        print(f"Aucun .state dans {state_input}")
        sys.exit(1)
    # nom de base pour nommer les futures sauvegardes (ex: "DonutPlains1")
    starting_state = os.path.basename(custom_files[0]).split("_ckpt")[0]
    env = retro.make(game="SuperMarioWorld-Snes-v0", state=retro.State.NONE)
else:
    starting_state = state_input if state_input else "YoshiIsland1"
    try:
        env = retro.make(game="SuperMarioWorld-Snes-v0", state=starting_state)
    except FileNotFoundError:
        print(f"Erreur : L'état '{starting_state}' est introuvable dans {VENV_DATA_DIR}.")
        sys.exit(1)

obs, _ = env.reset()
kb = X11Keyboard()

# Tampon circulaire de 10 secondes (300 snapshots pris toutes les 2 frames = 600 frames)
rewind_buffer = deque(maxlen=300)

def load_custom_state(env, idx):
    path = custom_files[idx]
    with gzip.open(path, "rb") as f:
        env.unwrapped.initial_state = f.read()   # so "0" (reset) also returns here
    obs, _ = env.reset()
    obs, _, _, _, _ = env.step([0] * 12)         # refresh the first frame
    rewind_buffer.clear()
    rewind_buffer.append(env.em.get_state())
    print(f"[INFO] State {idx + 1}/{len(custom_files)} : {os.path.basename(path)}")
    return obs

if custom_files:
    obs = load_custom_state(env, custom_idx)

frame_count = 0

ui_state = {
    "save_requested": False,
    "rewind_requested": False,
    "reset_requested": False,
    "always_run": False,
    "auto_save": False,
    "flash_timer": 0,
    "last_saved_name": ""
}

# Coordonnées des 4 boutons dans la barre supérieure (largeur 512, hauteur 55)
BTN_SAVE   = (6,   8, 130, 47)
BTN_REWIND = (136, 8, 256, 47)
BTN_RUN    = (262, 8, 386, 47)
BTN_RESET  = (392, 8, 506, 47)

def on_mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if BTN_SAVE[0] <= x <= BTN_SAVE[2] and BTN_SAVE[1] <= y <= BTN_SAVE[3]:
            ui_state["save_requested"] = True
        elif BTN_REWIND[0] <= x <= BTN_REWIND[2] and BTN_REWIND[1] <= y <= BTN_REWIND[3]:
            ui_state["rewind_requested"] = True
        elif BTN_RUN[0] <= x <= BTN_RUN[2] and BTN_RUN[1] <= y <= BTN_RUN[3]:
            ui_state["always_run"] = not ui_state["always_run"]
        elif BTN_RESET[0] <= x <= BTN_RESET[2] and BTN_RESET[1] <= y <= BTN_RESET[3]:
            ui_state["reset_requested"] = True

WINDOW_NAME = "Generateur de State"
cv2.namedWindow(WINDOW_NAME)
cv2.setMouseCallback(WINDOW_NAME, on_mouse_click)

print("\n=====================================================")
print("Contrôles temps réel (comme sur la vraie SNES) :")
print(" - Flèches Gauche/Droite : Marcher (ou Courir avec Maj/Shift)")
print(" - Flèche Bas            : S'accroupir / Entrer dans un tuyau")
print(" - Flèche Haut ou Espace : Sauter (Bouton B - hauteur selon maintien)")
print(" - Touche 'Z'            : Saut tournoyant (Bouton A)")
print(" - Touche 'M' ou Bouton  : Activer/Désactiver Course Auto (Bouton Y)")
print(" - Touche 'S' ou Bouton  : Sauvegarder un checkpoint")
print(" - Touche 'R' ou Bouton  : Reculer de 2 secondes (cumulable jusqu'à 10s)")
print(" - Touche '0' ou Bouton  : Recommencer le niveau au début")
print(" - Touche 'Q' ou Échap   : Quitter")
print("=====================================================\n")

running = True

try:
    while running:
        start_time = time.time()
        frame_count += 1

        # Pompage des événements de la fenêtre OpenCV (clics souris + rafraîchissement)
        cv2.waitKey(1)
        kb.update()

        if kb.just_pressed("Q") or kb.just_pressed("ESC"):
            running = False
            break
        if kb.just_pressed("S"):
            ui_state["save_requested"] = True
        if kb.just_pressed("R"):
            ui_state["rewind_requested"] = True
        if kb.just_pressed("M"):
            ui_state["always_run"] = not ui_state["always_run"]
        if kb.just_pressed("0"):
            ui_state["reset_requested"] = True

        if custom_files:
            if kb.just_pressed("N"):
                custom_idx = (custom_idx + 1) % len(custom_files)
                obs = load_custom_state(env, custom_idx)
            if kb.just_pressed("P"):
                custom_idx = (custom_idx - 1) % len(custom_files)
                obs = load_custom_state(env, custom_idx)

        # --- 1. LECTURE MATÉRIELLE DIRECTE DES TOUCHES ---
        # Format SNES : [B, Y, SELECT, START, UP, DOWN, LEFT, RIGHT, A, X, L, R]
        action = [0] * 12

        if kb.is_pressed("RIGHT"):
            action[7] = 1
        elif kb.is_pressed("LEFT"):
            action[6] = 1

        if kb.is_pressed("DOWN"):
            action[5] = 1

        if kb.is_pressed("UP") or kb.is_pressed("SPACE"):
            action[0] = 1  # Bouton B (Saut normal)

        if kb.is_pressed("Z"):
            action[8] = 1  # Bouton A (Saut tournoyant)

        if kb.is_pressed("SHIFT_L") or kb.is_pressed("SHIFT_R") or ui_state["always_run"]:
            action[1] = 1  # Bouton Y (Course / Attraper carapace)

        # --- 2. EXÉCUTION DU PAS D'ÉMULATION ---
        obs, reward, terminated, truncated, info = env.step(action)

        # --- 3. DÉTECTION INSTANTANÉE DE LA MORT EN RAM ---
        ram = env.get_ram()
        player_anim_state = ram[0x0071]  # 0x09 = Début exact de l'animation de mort
        game_mode = ram[0x0100]          # 0x0E = Retour à la carte du monde

        if player_anim_state == 0x09 or game_mode == 0x0E or terminated or truncated:
            print("[!] Mort détectée en RAM -> Rembobinage immédiat de 2 secondes.")
            ui_state["rewind_requested"] = True
        elif frame_count % 2 == 0:
            # Enregistrement d'un snapshot sain toutes les 2 frames
            rewind_buffer.append(env.em.get_state())

        # --- 4. TRAITEMENT DES ACTIONS (REWIND / RESET / SAVE) ---
        if ui_state["reset_requested"]:
            obs, _ = env.reset()
            rewind_buffer.clear()
            rewind_buffer.append(env.em.get_state())
            ui_state["reset_requested"] = False
            print("[INFO] Niveau réinitialisé au point de départ.")

        if ui_state["rewind_requested"]:
            if len(rewind_buffer) > 0:
                # Recule de 60 snapshots (60 * 2 = 120 frames = 2 secondes) sans vider le reste
                pops = min(60, len(rewind_buffer) - 1)
                for _ in range(pops):
                    rewind_buffer.pop()
                env.em.set_state(rewind_buffer[-1])
                # Rafraîchit l'image immédiatement après la restauration de l'état
                obs, _, _, _, _ = env.step([0] * 12)
            ui_state["rewind_requested"] = False

        if ui_state["save_requested"]:
            saved_name = save_checkpoint(env, starting_state)
            ui_state["last_saved_name"] = saved_name
            ui_state["flash_timer"] = 30
            ui_state["save_requested"] = False

        # --- 5. RENDU GRAPHIQUE ET BARRE D'OUTILS ---
        game_bgr = cv2.cvtColor(obs, cv2.COLOR_RGB2BGR)
        game_bgr = cv2.resize(game_bgr, (512, 448), interpolation=cv2.INTER_NEAREST)

        hud = game_bgr[:55, :].copy()
        hud[:] = (35, 35, 35)

        # Bouton SAUVEGARDER
        save_color = (40, 170, 40) if ui_state["flash_timer"] == 0 else (90, 250, 90)
        cv2.rectangle(hud, (BTN_SAVE[0], BTN_SAVE[1]), (BTN_SAVE[2], BTN_SAVE[3]), save_color, -1)
        cv2.putText(hud, "SAVE (S)", (28, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Bouton RECULER 2s
        cv2.rectangle(hud, (BTN_REWIND[0], BTN_REWIND[1]), (BTN_REWIND[2], BTN_REWIND[3]), (40, 120, 200), -1)
        cv2.putText(hud, "<< -2s (R)", (152, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        # Bouton COURSE AUTO
        run_color = (180, 120, 30) if ui_state["always_run"] else (80, 80, 80)
        run_text = "SPRINT: ON" if ui_state["always_run"] else "SPRINT: OFF"
        cv2.rectangle(hud, (BTN_RUN[0], BTN_RUN[1]), (BTN_RUN[2], BTN_RUN[3]), run_color, -1)
        cv2.putText(hud, run_text, (276, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Bouton RESET NIVEAU
        cv2.rectangle(hud, (BTN_RESET[0], BTN_RESET[1]), (BTN_RESET[2], BTN_RESET[3]), (160, 50, 50), -1)
        cv2.putText(hud, "RESET (0)", (408, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        if ui_state["flash_timer"] > 0:
            cv2.putText(
                game_bgr, f"SAUVEGARDE : {ui_state['last_saved_name']}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2, cv2.LINE_AA
            )
            ui_state["flash_timer"] -= 1

        frame_final = cv2.vconcat([hud, game_bgr])
        cv2.imshow(WINDOW_NAME, frame_final)

        # Verrouillage temporel à 60 FPS
        elapsed = time.time() - start_time
        sleep_time = (1.0 / 60.0) - elapsed
        if sleep_time > 0:
            time.sleep(sleep_time)

except KeyboardInterrupt:
    print("\nFermeture du script.")

finally:
    kb.close()
    cv2.destroyAllWindows()
    env.close()
    if saved_states_list:
        print("\n=====================================================")
        print(f"{len(saved_states_list)} états générés et copiés dans .venv !")
        print("Liste prête à copier dans train.py :")
        print("training_levels = [")
        print(f"    '{starting_state}',")
        for st in saved_states_list:
            print(f"    '{st}',")
        print("]")
        print("=====================================================")