"""
Train an agent using a Genetic Algorithm (Neuroevolution) with PyGAD
"""

import argparse
import gymnasium as gym
import numpy as np
from gymnasium.wrappers import TimeLimit
import stable_retro as retro
import pygad
import os


class StochasticFrameSkip(gym.Wrapper):
    """
    Wrapper temporel original : Saute des trames et ajoute de la stochasticité.
    """
    def __init__(self, env, n, stickprob):
        gym.Wrapper.__init__(self, env)
        self.n = n
        self.stickprob = stickprob
        self.curac = None
        self.rng = np.random.RandomState()
        self.supports_want_render = hasattr(env, "supports_want_render")

    def reset(self, **kwargs):
        self.curac = None
        return self.env.reset(**kwargs)

    def step(self, ac):
        terminated = False
        truncated = False
        totrew = 0
        for i in range(self.n):
            if self.curac is None:
                self.curac = ac
            elif i == 0:
                if self.rng.rand() > self.stickprob:
                    self.curac = ac
            elif i == 1:
                self.curac = ac
                
            if self.supports_want_render and i < self.n - 1:
                ob, rew, terminated, truncated, info = self.env.step(
                    self.curac,
                    want_render=False,
                )
            else:
                ob, rew, terminated, truncated, info = self.env.step(self.curac)
            totrew += rew
            if terminated or truncated:
                break
        return ob, totrew, terminated, truncated, info

class GAObservationWrapper(gym.ObservationWrapper):
    """
    Convertit la matrice RGB de l'émulateur en un vecteur 1D compressé
    strictement dimensionné pour un algorithme génétique.
    """
    def __init__(self, env):
        super().__init__(env)
        # Vecteur 1D de 256 valeurs
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(256,), dtype=np.float32)

    def observation(self, obs):
        # 1. Conversion RGB vers Niveaux de gris (Luminance)
        gray = np.dot(obs[...,:3], [0.2989, 0.5870, 0.1140])
        # 2. Sous-échantillonnage géométrique : 224x256 -> 16x16
        small = gray[::14, ::16]
        # 3. Aplatissement et normalisation entre 0 et 1
        return (small.flatten() / 255.0).astype(np.float32)

def make_retro(*, game, state=None, max_episode_steps=1000, scenario=None):
    if state is None:
        state = retro.State.DEFAULT
    
    # render_mode="human" force l'affichage visuel à l'écran
    env = retro.make(game, state, scenario=scenario, render_mode="human")
    env = StochasticFrameSkip(env, n=4, stickprob=0.25)
    
    # max_episode_steps réduit : empêche l'algorithme de perdre du temps sur des agents immobiles
    if max_episode_steps is not None:
        env = TimeLimit(env, max_episode_steps=max_episode_steps)
        
    env = GAObservationWrapper(env)
    env = SMWDiscreteActionWrapper(env)
    return env

def compute_action(observation, solution):
    """
    Inférence mathématique vers un espace discret de 13 actions.
    """
    # Extraction de la topologie : 13 sorties au lieu de 12.
    # Poids (13 * 256) = 3328. Biais = 13.
    W = solution[0:3328].reshape(13, 256)
    b = solution[3328:3341]
    
    logits = np.dot(W, observation) + b
    
    # Sélection de l'indice (0 à 12) correspondant à la valeur la plus élevée
    action = np.argmax(logits)
    
    return action # L'entier est transmis au wrapper qui s'occupe de la conversion

def fitness_func(ga_instance, solution, solution_idx):
    """
    Évalue un vecteur de poids en lui faisant jouer un épisode complet.
    """
    # Le parser args n'est pas accessible ici, les valeurs sont codées en dur pour l'optimiseur
    env = make_retro(game="SuperMarioWorld-Snes-v0")
    observation, info = env.reset()
    
    total_fitness = 0
    done = False
    
    while not done:
        action = compute_action(observation, solution)
        observation, reward, terminated, truncated, info = env.step(action)
        total_fitness += reward
        done = terminated or truncated
        
    env.close()
    
    # Pénalité stricte si l'agent fait un score nul ou négatif (facilite la sélection)
    if total_fitness <= 0:
        total_fitness = 0.001 
        
    return total_fitness

def on_generation(ga_instance):
    """
    Affiche la progression dans le terminal à chaque fin de génération.
    """
    print(f"Génération : {ga_instance.generations_completed}")
    print(f"Meilleur score de la génération : {ga_instance.best_solution()[1]}")
    print("-" * 30)

class SMWDiscreteActionWrapper(gym.ActionWrapper):
    """
    Restricts the SNES action space to a clean set of essential Mario moves.
    """
    def __init__(self, env):
        super().__init__(env)
        self._actions = [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 0: NOOP
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 1: Right
            [1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 2: Right + Jump
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 3: Right + Run
            [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],  # 4: Right + Run + Jump
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 5: Left
            [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 6: Left + Jump
            [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 7: Left + Run
            [1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # 8: Left + Run + Jump
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 9: Jump straight up
            [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],  # 10: Duck
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # 11: Spin Jump
            [0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0],  # 12: Right + Run + Spin Jump
        ]
        self.action_space = gym.spaces.Discrete(len(self._actions))

    def action(self, act):
        return self._actions[act]
    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="SuperMarioWorld-Snes-v0")
    parser.add_argument("--scenario", default="scenario.json")
    args = parser.parse_args()

    # Calcul du nombre exact de paramètres (gènes) du réseau
    num_inputs = 256
    num_outputs = 13
    num_weights = (num_outputs * num_inputs) + num_outputs # 3072 + 12 = 3084
    
    print("Démarrage de l'apprentissage génétique...")
    print(f"Taille du génotype : {num_weights} paramètres.")
    
    ga_instance = pygad.GA(
        num_generations=50,
        num_parents_mating=5,      # Nombre d'individus sélectionnés pour la reproduction
        fitness_func=fitness_func, # Fonction de rappel d'évaluation
        sol_per_pop=20,            # Taille de la population (réduite pour accélérer l'exécution CPU)
        num_genes=num_weights,
             parallel_processing=["process", 8],     # Longueur du vecteur
        init_range_low=-1.0,       # Initialisation des poids (minimum)
        init_range_high=1.0,       # Initialisation des poids (maximum)
        mutation_percent_genes=10, # 10% des poids sont mutés par génération
        mutation_type="random",
        crossover_type="uniform",
        on_generation=on_generation
    )
    
    ga_instance.run()
    
    # Sauvegarde des poids du meilleur modèle final
    ga_instance.save("meilleur_modele_mario_ga")
    print("Entraînement terminé. Modèle sauvegardé.")

if __name__ == "__main__":
    main()