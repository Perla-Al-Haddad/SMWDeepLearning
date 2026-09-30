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
