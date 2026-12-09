import argparse
import random
from collections import deque
import gymnasium as gym
import minigrid
import numpy as np
import torch
from torch import nn
from transformers import CLIPModel, CLIPProcessor
from PIL import Image

# Empty-room navigation: the language instruction is the environment mission.
def expert(env):
    e = env.unwrapped
    start = (*map(int, e.agent_pos), int(e.agent_dir))
    queue = deque([(start, [])]); seen = {start}
    directions = [(1,0),(0,1),(-1,0),(0,-1)]
    while queue:
        (x,y,d), path = queue.popleft()
        cell = e.grid.get(x,y)
        if cell is not None and cell.type == 'goal':
            return path
        dx,dy = directions[d]
        for action, state in [(0,(x,y,(d-1)%4)),(1,(x,y,(d+1)%4)),(2,(x+dx,y+dy,d))]:
            a,b,_ = state
            if not (0 <= a < e.width and 0 <= b < e.height): continue
            obj = e.grid.get(a,b)
            if state in seen or (obj is not None and not obj.can_overlap()): continue
            seen.add(state); queue.append((state,path+[action]))
    raise RuntimeError('No route found')

class Policy(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.net = nn.Sequential(nn.Linear(dim*2,128),nn.ReLU(),nn.Linear(128,3))
    def forward(self,x): return self.net(x)

@torch.no_grad()
def features(env, obs, model, processor, device):
    image = Image.fromarray(env.render())
    inputs = processor(text=[obs['mission']],images=image,return_tensors='pt',padding=True).to(device)
    out = model(**inputs)
    return torch.cat([out.image_embeds,out.text_embeds],dim=1).cpu()

def main():
    p=argparse.ArgumentParser(); p.add_argument('--episodes',type=int,default=20); p.add_argument('--epochs',type=int,default=30); p.add_argument('--seed',type=int,default=42); p.add_argument('--eval-episodes',type=int,default=10); args=p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(device).eval()
    processor=CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
    env=gym.make('MiniGrid-Empty-Random-6x6-v0',render_mode='rgb_array')
    xs=[]; ys=[]
    for i in range(args.episodes):
        obs,_=env.reset(seed=args.seed+i)
        for action in expert(env):
            xs.append(features(env,obs,model,processor,device)); ys.append(action)
            obs,_,terminated,truncated,_=env.step(action)
            if terminated or truncated: break
    x=torch.cat(xs); y=torch.tensor(ys); policy=Policy(model.config.projection_dim)
    optimizer=torch.optim.Adam(policy.parameters(),lr=0.003)
    for epoch in range(args.epochs):
        optimizer.zero_grad(); loss=nn.functional.cross_entropy(policy(x),y); loss.backward(); optimizer.step()
        if epoch%5==0 or epoch==args.epochs-1: print(f'Epoch {epoch+1}: loss={loss.item():.4f}')
    policy.eval(); correct=total=success=0
    with torch.no_grad():
        for i in range(args.eval_episodes):
            seed=args.seed+10000+i; obs,_=env.reset(seed=seed)
            for action in expert(env):
                correct+=int(policy(features(env,obs,model,processor,device)).argmax(1).item()==action); total+=1
                obs,_,term,trunc,_=env.step(action)
                if term or trunc: break
            obs,_=env.reset(seed=seed)
            for _ in range(40):
                action=policy(features(env,obs,model,processor,device)).argmax(1).item()
                obs,reward,term,trunc,_=env.step(action)
                if term or trunc:
                    success+=int(reward>0); break
    print(f'Held-out action accuracy: {correct/max(total,1):.2%}')
    print(f'Navigation success: {success/args.eval_episodes:.2%}')
    torch.save(policy.state_dict(),'policy.pt'); env.close()

if __name__=='__main__': main()
