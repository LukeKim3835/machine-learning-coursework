import numpy as np
import pandas as pd
import pymc as pm
from hmmlearn import hmm


def load_deaths_and_temps():

    csv_path = pm.get_data("deaths_and_temps_england_wales.csv")
    df = pd.read_csv(csv_path)


    if "deaths" not in df.columns or "temp" not in df.columns:
        raise ValueError("Expected columns 'deaths' and 'temp' in data frame.")

    return df


def discretise_temperature(series, n_states=3):

    temp_states, bin_edges = pd.qcut(
        series,
        q=n_states,
        labels=False,
        retbins=True,
        duplicates="drop",
    )

    return temp_states.to_numpy(dtype=int), bin_edges


def discretise_deaths(series, n_levels=3):

    death_levels, bin_edges = pd.qcut(
        series,
        q=n_levels,
        labels=False,
        retbins=True,
        duplicates="drop",
    )

    return death_levels.to_numpy(dtype=int), bin_edges


# supervised estimation for HMM1

def estimate_hmm1_supervised(temp_states, death_levels, n_states, n_obs):

    temp_states = np.asarray(temp_states, dtype=int)
    death_levels = np.asarray(death_levels, dtype=int)
    T = temp_states.shape[0]
    if death_levels.shape[0] != T:
        raise ValueError("temp_states and death_levels must have same length")


    pi_counts = np.zeros(n_states, dtype=float)
    pi_counts[temp_states[0]] += 1.0
    pi = (pi_counts + 1.0) / (pi_counts.sum() + n_states)

    # A[i, j] = P(S_t = j | S_{t-1} = i)
    A_counts = np.ones((n_states, n_states), dtype=float)  # Laplace smoothing
    for t in range(1, T):
        i = temp_states[t - 1]
        j = temp_states[t]
        A_counts[i, j] += 1.0
    A = A_counts / A_counts.sum(axis=1, keepdims=True)

    # B[i, k] = P(O_t = k | S_t = i)
    B_counts = np.ones((n_states, n_obs), dtype=float)  # Laplace smoothing
    for t in range(T):
        i = temp_states[t]
        k = death_levels[t]
        B_counts[i, k] += 1.0
    B = B_counts / B_counts.sum(axis=1, keepdims=True)


    model = hmm.MultinomialHMM(
        n_components=n_states,
        init_params="",
        n_trials=1,
    )
    model.startprob_ = pi
    model.transmat_ = A
    model.emissionprob_ = B

    return model, pi, A, B



# unsupervised training for HMM2 (hmmlearn)

def train_hmm2_unsupervised(death_levels, n_states, n_obs, random_state=0):

    death_levels = np.asarray(death_levels, dtype=int)
    T = death_levels.shape[0]

    obs_seq = np.eye(n_obs, dtype=int)[death_levels]  # shape (T, n_obs)

    model = hmm.MultinomialHMM(
        n_components=n_states,
        random_state=random_state,
        n_trials=1,
    )


    model.fit(obs_seq)

    return model




def build_hmms(n_temp_states=3, random_state=0):

    df = load_deaths_and_temps()

    # discretise temperature and deaths
    temp_states, temp_bins = discretise_temperature(df["temp"], n_states=n_temp_states)
    death_levels, death_bins = discretise_deaths(df["deaths"], n_levels=3)

    df = df.copy()
    df["temp_state"] = temp_states
    df["death_level"] = death_levels

    # HMM1 supervised estimation
    HMM1, pi, A, B = estimate_hmm1_supervised(
        temp_states=temp_states,
        death_levels=death_levels,
        n_states=n_temp_states,
        n_obs=3,
    )

    # HMM2 unsupervised training
    HMM2 = train_hmm2_unsupervised(
        death_levels=death_levels,
        n_states=n_temp_states,
        n_obs=3,
        random_state=random_state,
    )

    return df, HMM1, HMM2




if __name__ == "__main__":
    df, HMM1, HMM2 = build_hmms()
    print("Data shape:", df.shape)
    print("HMM1 (supervised) startprob_:", HMM1.startprob_)
    print("HMM1 transmat_ shape:", HMM1.transmat_.shape)
    print("HMM1 emissionprob_ shape:", HMM1.emissionprob_.shape)
    print("HMM2 (unsupervised) transmat_ shape:", HMM2.transmat_.shape)