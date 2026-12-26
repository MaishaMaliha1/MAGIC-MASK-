
import numpy as np
from buffer import modulate

def annotate_decision(mask_system, critic, buffer, observations, state, *,
                      policy_actions=None, intervention_result=None):
    
    p, z, _ = mask_system.forward(np.asarray(observations)[None])
    proximity = buffer.proximity(z[0])
    final = modulate(p[0], proximity, mask_system.cfg.alpha_prox)
    result = {"coupled_keep": p[0].tolist(), "final_keep": final.tolist(),
              "critic_prediction": float(critic.predict(np.asarray(state)[None])[0])}
    if policy_actions is not None:
        result["policy_actions"] = np.asarray(policy_actions).tolist()
    if intervention_result is not None:
        result.update(reference_return=intervention_result.reference,
                      individual_returns=intervention_result.individual.tolist(),
                      joint_return=intervention_result.joint,
                      individual_drops=intervention_result.individual_drops.tolist(),
                      joint_drop=intervention_result.joint_drop,
                      coordination_remainder=intervention_result.criticality)
    return result
