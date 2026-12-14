VIZDOOM: https://vizdoom.farama.org/index.html
https://github.com/Alberto-00/Super-Mario-Bros-AI
https://smwspeedruns.com/Overworld_Data_Format
https://github.com/aleju/mario-ai
https://github.com/szmyty/OpenAI-Retro-SuperMarioWorld-SNES/

TODO: 
- display reward for each env in RT - done
- punish harshly for going backwards and reward more for going foward. - done
- reward more for jumping only when necessary ? - done
- reward a bit when mario hold on to his power up longer, especially cape and punish harshly when he loses it - done
- he does still get stuck on walls sometimes. I guess the best solution is to punish him harshly when xSpeed is 0. 
- reward him the more he runs on a high y level. to encourage him to stay on higher platforms more. might be tricky. maybe reward him when landing on high surfaces only ?
- setup randomized starts by generating custom state files. (VERY IMPORTANT!!!!)
- maybe reward him on killing enemies? now that the reward for going foward is well established maybe it would be good to also reward him when he kills an enemy. This way when he stomps on a bullet he will register that as a good action and will be more likely to hit it instead of being hit by it. 

https://www.youtube.com/watch?v=lPYWaUAq_dY&start=2
https://www.youtube.com/redirect?event=video_description&redir_token=QUZZTVljR3VVTU1WSjJwRHJ5WHhDbGswdkZUMnxBTl9pYzRmOXBoWDQwSGFpVEI1dkhUcW9tNUZQRmRMOXZFdTFfSVRubExiN3RJaFI0UXRabS0zSWxRUTdCX0ppdDhuRnVfY3Y0bW5scXp4cGpOLXZ6dmVScDktVzZ3dngtMWtT&q=https%3A%2F%2Fwww.videogames.ai%2F2019%2F01%2F29%2FSetup-OpenAI-baselines-retro.html&v=LRgGSQGNZeE

- it's still jumping a lot despite the punishment... how to encourage it to jump only when necessary?
different 
- it's probably not helpful that different levels have different backgrounds... since we're training in cnn it probably doesn't help. We could look into image treatment options to extract only the contours of the image that are relevant to the gameplay. backgrounds of course have their own contours but we at least know that all black pixels are related to the actual playable scene. And maybe since this is a pixelated game we can just filter out all black pixels instead of using a complex contour extracting algorithm. Passing binary images will surely cost less than grey (255 vs 1). maybe then we would need to reduce the compressing of the image. 
256 × 224 (2) vs 84x84 (255)
114688 vs 1799280
winner

Update: implemented and working. Since we know enemy positions, we could make it easier for the model by superposing red squares on top of the enemies and a green or blue square over mario to make it eaiser for it to parse danger 

- Check if we need to actually create our own model or is training state of the art models from libraries enough while refining parameters. 

Goal:
5 pages
baseline
question experimentale -> reponse
Can you train an AI using a cnn network instead of mlp when the ram data is not available? 
Yes. When the raw data is not available, mlp training becomes very difficult, but a cnn network with image treatment gives a good alternative for training.

PPO : 
8.4 h - 280fps training time
39.2 h - 60fps real time

YoshiIsland1 - 82%
YoshiIsland2 - 30%
DonutPlains1 - 74%

DQN : after 24h of training
DonutPlains1 - 19%
YoshiIsland1 - 33%
YoshiIsland2 - 44% (DQN a moins de overfit ? il généralise mieux les niveaux inconnu ?)

DQN : after 48h of training :
DonutPlains1 - 48%
YoshiIsland1 - 32%
YoshiIsland2 - 6% 



