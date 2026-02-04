import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import torch

class ESGenv(gym.Env):

    def __init__(self, alpha=1, beta=100, gamma=3):
        super().__init__()
        
        # Define action and observation space
        # Actions:
        self.action_space = spaces.Box(low=0.0,high=1.0,shape=(269,),dtype=np.float32)
        
        # Observation:
        self.observation_space = spaces.Box(low=0.0,high=20.0,shape=(269,11),dtype=np.float32)

        self.num_timesteps = 18

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        metadata = pd.read_parquet('./data/metadata.parquet', engine='fastparquet')
        price = pd.read_parquet('./data/price.parquet', engine='fastparquet')
        universe = pd.read_parquet('./data/universe.parquet', engine='fastparquet')
        esg_score = pd.read_parquet('./data/esg_score.parquet', engine='fastparquet')
        itr = pd.read_parquet('./data/itr.parquet', engine='fastparquet')
        # Ensure indices are datetime
        if not isinstance(price.index, pd.DatetimeIndex):
            price.index = pd.to_datetime(price.index)
        if not isinstance(itr.index, pd.DatetimeIndex):
            itr.index = pd.to_datetime(itr.index)

        price_rolling_30d = price.rolling(window='30D', min_periods=1).mean()

        price_30d = price_rolling_30d.reindex(itr.index, method='ffill')

        self.timestep = itr.index.tolist()
        self.metadata = metadata
        self.itr = itr
        self.esg_score = esg_score
        self.price = price_30d
        self.universe = universe
        listedataframe = []
        datatimestepmoinsun = pd.DataFrame(
            0.0,
            index=metadata.ID,
            columns=["itrmoinsun","pricemoinsun","esgmoinsun"]
        )
        datatimestepmoinsdeux = pd.DataFrame(
            0.0,
            index=metadata.ID,
            columns=["itrmoinsdeux","pricemoinsdeux","esgmoinsdeux"]
        )

        for timestep in itr.index:
            datatimestep = pd.DataFrame({"esg":esg_score.loc[timestep],"itr":itr.loc[timestep].values,"price":price_30d.loc[timestep].values})
            datatimestep["mask"] = datatimestep.apply(lambda row: any(pd.isna(x) for x in row), axis=1)
            datasectortimestep = pd.DataFrame(columns=["mask"])
            for sector in metadata["SECTOR"].unique():
                if pd.isna(sector):
                    data_sector = metadata[metadata["SECTOR"].isna()]
                    data_sector["mask"] = [False for i in range(len(data_sector))]
                    data_sector = data_sector.set_index("ID")
                    data_sector = data_sector[["mask"]]
                else:
                    liste_entreprise = metadata[metadata["SECTOR"] == sector].ID.unique()
                    esg_score_sector = esg_score.loc[timestep, liste_entreprise]
                    universe_sector = universe.loc[timestep, liste_entreprise]
                    data_sector = pd.merge(esg_score_sector, universe_sector, left_index=True, right_index=True)
                    data_sector = data_sector.rename(columns={data_sector.columns[0]: "ESG_SCORE", data_sector.columns[1]: "UNIVERSE"})
                    data_sector = data_sector.sort_values(by="ESG_SCORE", ascending=True)
                    data_sector["UNIVERSE"] = data_sector["UNIVERSE"] / data_sector["UNIVERSE"].sum(skipna=True)
                    data_sector["CUMUL"] = data_sector["UNIVERSE"].cumsum()
                    data_sector["NB"] = [i for i in range(len(data_sector))]
                    data_sector["mask"] = data_sector["NB"] <= data_sector[data_sector.CUMUL>=0.30]["NB"].values[0]
                    data_sector = data_sector[["mask"]]
                datasectortimestep = pd.concat(
                    [datasectortimestep, data_sector]
                )
            datatimestep = pd.merge(
                datatimestep, datasectortimestep, left_index=True, right_index=True
            )
            datatimestep["mask"]= datatimestep.apply(lambda row: row["mask_x"] or row["mask_y"], axis=1)
            datatimestep = datatimestep[["itr","price","esg","mask"]].fillna(0)
            dataframe_complet = pd.merge(datatimestepmoinsun, datatimestep, left_index=True, right_index=True)
            dataframe_complet = pd.merge(datatimestepmoinsdeux, dataframe_complet, left_index=True, right_index=True)
            datatimestepmoinsun = datatimestep[["itr","price","esg"]].rename(columns={"itr": "itrmoinsun", "price": "pricemoinsun", "esg": "esgmoinsun"})
            datatimestepmoinsdeux = datatimestepmoinsun[["itrmoinsun","pricemoinsun","esgmoinsun"]].rename(columns={"itr": "itrmoinsdeux", "price": "pricemoinsdeux", "esg": "esgmoinsdeux"})
            listedataframe.append(dataframe_complet)
        self.listedataframe = listedataframe

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.n=0
        dataframe_actif = self.listedataframe[0]
        dataframe_actif["weights"]=[0.0 for i in range(len(dataframe_actif))]
        observation = torch.tensor(dataframe_actif.astype("float32").to_numpy(), dtype=torch.float32)
        info = {}
        return observation, info

    def step(self, action):
        self.n += 1
        if self.n == self.num_timesteps:
            terminated = True
        else:
            terminated = False
        new_universe = self.universe.copy()
        new_universe[:]=0.0
        new_universe.loc[self.timestep[(self.n)-1]] = pd.Series(action,index=self.metadata.ID)
        perf_model = portfolio_with_drift(new_universe, self.price)[0][self.timestep[(self.n)-1]]
        perf_msci = portfolio_with_drift(self.universe, self.price)[0][self.timestep[(self.n)-1]]
        
        temperature_component = (1.0 if compute_temperature(self.itr, self.timestep[self.n-1]+pd.Timedelta(days=1), pd.Series(action,index=self.metadata.ID))>2.0 else 0.0)
        
        reward = - self.alpha * np.abs(perf_model - perf_msci) - self.beta * temperature_component
        
        if self.n > 1:
            reward -= self.gamma * compute_turnover(self.old_weights, pd.Series(action,index=self.metadata.ID))
            
        if pd.isna(reward) or np.isnan(reward):
            reward = 0.0
            
        self.old_weights = pd.Series(action,index=self.metadata.ID)
        dataframe_actif = self.listedataframe[(self.n)-1]
        dataframe_actif["weights"]=self.old_weights.reindex(dataframe_actif.index)
        observation = torch.tensor(dataframe_actif.astype("float32").to_numpy(), dtype=torch.float32)
        truncated = False
        info = {}
        return observation, reward, terminated, truncated, info

# Example usage
if __name__ == "__main__":
    env = ESGenv()
    obs, info = env.reset()
    print(f"Initial observation: {obs}")
    
    for _ in range(5):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"Action: {action}, Observation: {obs}, Reward: {reward}")
        env.render()
