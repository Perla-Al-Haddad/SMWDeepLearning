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

