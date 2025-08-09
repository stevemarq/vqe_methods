#!/usr/bin/env python
# coding: utf-8

# ## <center> Quantum Computing and Simulations 
# ## <center> Optimized VQE For Quantum Chemistry Simulations
# <center> PHYS UN3084
# <center> Steve Marquez

# # Preamble:

# In[1]:


# pip install qiskit-nature
# pip install qiskit=="1.2.4"


# In[2]:


import time
import warnings
warnings.filterwarnings("ignore")


# In[3]:


import qiskit
import qiskit_nature
import qiskit_aer
import qiskit_algorithms
print("Qiskit version:", qiskit.__version__)
print("Qiskit Nature version:", qiskit_nature.__version__)
print("Qiskit Aer version:", qiskit_aer.__version__)
print("Qiskit Algorithms version:", qiskit_algorithms.__version__)


# In[4]:


import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

import numpy as np

from qiskit_aer import AerSimulator
from qiskit.circuit.library import TwoLocal
from qiskit_aer.primitives import Estimator
from qiskit_algorithms.utils import algorithm_globals
from qiskit.quantum_info import SparsePauliOp


from qiskit_algorithms.optimizers import SPSA, SLSQP, COBYLA, L_BFGS_B
from qiskit_algorithms.minimum_eigensolvers import NumPyMinimumEigensolver, VQE, AdaptVQE

from qiskit_nature.second_q.transformers import FreezeCoreTransformer
from qiskit_nature.second_q.formats.molecule_info import MoleculeInfo
from qiskit_nature.second_q.mappers import ParityMapper, JordanWignerMapper, BravyiKitaevMapper,TaperedQubitMapper 
from qiskit_nature.second_q.circuit.library import UCCSD, HartreeFock
from qiskit_nature.second_q.drivers import PySCFDriver
from qiskit_nature.second_q.algorithms import GroundStateEigensolver


# In[5]:


qiskit_nature.settings.use_pauli_sum_op = False
# seed = 170
seed = 50
algorithm_globals.random_seed = seed


# # Functions and VQE Variants

# In[6]:


# for simplicity: only works with diatomic molecules
def get_circuit_depth(ansatz):
    return ansatz.decompose().depth()

    
def get_mol_info(atoms, dist):  
    molecule = MoleculeInfo(symbols=atoms,
                            coords=([0.0, 0.0, 0.0], [dist, 0.0, 0.0]),
                            multiplicity=1, 
                            charge=0,)
    return molecule


def run_vqe(molecule, distances, mapper, optimizer, approximation=True, exact_energies=False, noisy=False, vqe_var="STD"):

    results = {"vqe":[], "exact":[], "pauli_words_count":[], "num_ansatz_params": []}
    
    for dist in distances:

        molecule_info = get_mol_info(molecule, dist)
        driver = PySCFDriver.from_molecule(molecule_info, basis="sto3g")
        properties = driver.run()
        problem = FreezeCoreTransformer(freeze_core=True, remove_orbitals=[-3, -2]).transform(properties)
        num_particles = problem.num_particles
        num_spatial_orbitals = problem.num_spatial_orbitals
        hamiltonian = mapper.map(problem.second_q_ops()[0])

        if noisy:
            noiseless_estimator = Estimator(run_options={"shots": 2048}, approximation=approximation)
        else: 
            noiseless_estimator = Estimator(run_options={"seed": seed, "shots": 2048},
                                            transpile_options={"seed_transpiler": seed},
                                            approximation=approximation)
        
        
        init_state = HartreeFock(num_spatial_orbitals, num_particles, mapper) 
        
        ansatz = UCCSD(num_spatial_orbitals, num_particles, mapper, initial_state=init_state)

        if exact_energies:
            sol = NumPyMinimumEigensolver().compute_minimum_eigenvalue(hamiltonian)
            exact_result = problem.interpret(sol)
            results["exact"].append(exact_result.total_energies[0].real)    
        else:
            vqe = VQE(noiseless_estimator, ansatz, optimizer, initial_point=[0] * ansatz.num_parameters)
            if vqe_var == "STD":
                pass
            elif vqe_var == "ADAPT":
                vqe = AdaptVQE(vqe)

            elif vqe_var == "ModCLUSTER":

                tapered_mapper = problem.get_tapered_mapper(mapper)
                hamiltonian = tapered_mapper.map(problem.second_q_ops()[0])

                num_qubits = 6  # hard coded this part 
                layer_1 = [(0, 5),(1,4),(2,3)]
                layer_2 = [(0, 3),(1,2),(4,5)]
                ansatz = TwoLocal(num_qubits, 'ry', 'cx',[layer_1,layer_2]
                                  ,reps=8, parameter_prefix = 'theta',)
                
                vqe = VQE(noiseless_estimator, ansatz, optimizer, initial_point=[0] * ansatz.num_parameters)
                
                

    
            vqe_calc = vqe.compute_minimum_eigenvalue(hamiltonian)
            vqe_result = problem.interpret(vqe_calc).total_energies[0].real
            results["vqe"].append(vqe_result)
            final_ansatz = vqe_calc.optimal_parameters
            num_params = len(final_ansatz)
            results["num_ansatz_params"].append(num_params)
           

        if hasattr(hamiltonian, "primitive"):
            pauli_op = hamiltonian.primitive
        elif isinstance(hamiltonian, SparsePauliOp):
            pauli_op = hamiltonian
        else:
            raise TypeError("Unexpected Hamiltonian type")
        
        num_pauli_words = len(pauli_op)
        results["pauli_words_count"].append(num_pauli_words)
        

    if not exact_energies:
        depth = get_circuit_depth(ansatz)
        print(f'{vqe_var} circuit depth: {depth}')
    
    return results


# In[7]:


def run_simulation(molecule, distances, mapper, optimizer, num_trials, exact_energies=False, noisy=False, vqe_var="STD"):
    assert len(molecule) == 2, "Only diatomic molecules are allowed in this version"
    
    result = {'vqe': np.empty((num_trials, len(distances))),
              'exact': [], 
              'pauli_words' : [],
              'ansatz_params':[]}

    
    std_dev = np.zeros(len(distances))
    for i in range(num_trials):
        print(f'--- Starting Trial {i+1} / {num_trials} ---')
        raw_result = run_vqe(molecule, distances, mapper, optimizer, approximation=True,
                             exact_energies=exact_energies,noisy=noisy, vqe_var=vqe_var)
        if len(raw_result['vqe']) != 0:
            result['vqe'][i] = np.array(raw_result['vqe']) 
        result['exact'] = raw_result['exact']
        result['pauli_words'] = raw_result["pauli_words_count"]
        result['ansatz_params'] = raw_result["num_ansatz_params"]
    std_dev = np.std(result['vqe'], axis=0)
    result['vqe'] =  np.mean(result['vqe'], axis=0)
    return result, std_dev
    


# # RESULTS

# In[8]:


distances = np.arange(1.0, 4.0, 0.2)
mapper = JordanWignerMapper()
optimizer = L_BFGS_B(maxiter=50, ftol=1e-5)
num_trials = 1
molecule = ["Li", "H"]


# ## Noiseless Simulations

# In[9]:


start = time.time()
result_1, result_1_std_dev = run_simulation(molecule,
                                            distances, 
                                            mapper, 
                                            optimizer, 
                                            num_trials, exact_energies=False)
end = time.time()
print(f'VQE Simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')


# In[10]:


# ------------------------------------------------------------------------------------------------------------
start = time.time()
exact, _ = run_simulation(molecule,
                          distances,
                          mapper,
                          optimizer, num_trials, exact_energies=True)
end = time.time()
print(f'Exact simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')


# In[11]:


# ------------------------------------------------------------------------------------------------------------
start = time.time()
result_2, result_2_std_dev = run_simulation(molecule, 
                                            distances,
                                            mapper,
                                            optimizer,
                                            num_trials, exact_energies=False, vqe_var="ADAPT")
end = time.time()
print(f'ADAPT VQE Simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')


# In[12]:


# ------------------------------------------------------------------------------------------------------------
start = time.time()
cluster_optimizer = SLSQP(maxiter=500)
cluster_mapper = ParityMapper()

result_3, result_3_std_dev = run_simulation(molecule,
                                            distances,
                                            cluster_mapper,
                                            cluster_optimizer,
                                            num_trials, exact_energies=False, vqe_var="ModCLUSTER")
end = time.time()
print(f'MODULAR CLUSTER VQE Simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')


# In[25]:


plt.scatter(distances, exact["exact"], label="Exact Energy",  color='red', marker='x', s=100)

plt.errorbar(distances, result_1["vqe"], yerr=result_1_std_dev, label="VQE", color='green')
plt.errorbar(distances, result_2["vqe"], yerr=result_2_std_dev, label="ADAPT VQE", color='blue')
plt.errorbar(distances, result_3["vqe"], yerr=result_3_std_dev, label="MOD CLUSTER VQE", color='purple')


plt.xlabel("Bond Length (Angstrom)")
plt.ylabel("Energy (au)")
plt.legend()
plt.xticks(distances)
plt.show()


exact_min = min(exact["exact"])
vqe_min = min(result_1["vqe"])
adapt_vqe_min = min(result_2["vqe"])
mod_cluster_vqe_min = min(result_3["vqe"])


exact_idx = np.argmin(exact["exact"])
vqe_idx = np.argmin(result_1["vqe"])
adapt_vqe_idx = np.argmin(result_2["vqe"])
mod_cluster_vqe_idx = np.argmin(result_3["vqe"])


print(f'{"Min Exact energy:"     :<30} {exact_min:.2f} at distance {(exact_idx * 0.2)+1} angstrom')
print(f'{"Min VQE energy:"       :<30} {vqe_min:.2f} at distance {(vqe_idx * 0.2)+1} angstrom')
print(f'{"Min ADAPT VQE energy:" :<30} {adapt_vqe_min:.2f} at distance {(adapt_vqe_idx * 0.2) +1 } angstrom')
print(f'{"Min MOD CLUSTER VQE energy:" :<30} {mod_cluster_vqe_min:.2f} at distance {(mod_cluster_vqe_idx * 0.2) +1 } angstrom')




# In[26]:


error_vqe = np.abs(np.subtract(np.array(exact["exact"]), np.array(result_1["vqe"]))) 
error_adapt_vqe = np.abs(np.subtract(np.array(exact["exact"]), np.array(result_2["vqe"])))
error_mod_cluster_vqe = np.abs(np.subtract(np.array(exact["exact"]), np.array(result_3["vqe"])))


plt.plot(distances, error_vqe, label="VQE Energy", color='green')
plt.plot(distances, error_adapt_vqe, label="ADAPT VQE Energy", color='blue')
plt.plot(distances, error_mod_cluster_vqe, label="MOD CLUSTER VQE Energy", color='purple')

plt.xlabel("Bond Length (Angstrom)")
plt.ylabel("Error (au)")
plt.legend()
plt.xticks(distances)
plt.show()


# In[15]:


plt.plot(distances, result_1['pauli_words'], label="VQE Energy", color='green')
plt.plot(distances, result_2['pauli_words'], label="ADAPT VQE Energy", color='blue')
plt.plot(distances, result_3['pauli_words'], label="MOD CLUSTER VQE Energy", color='purple')

# ymin = min(np.minimum(result_1["pauli_words"], result_2["pauli_words"]))
# ymax = max(np.maximum(result_1["pauli_words"], result_2["pauli_words"]))
# yticks = np.arange(ymin, ymax, 1)
# plt.yticks(yticks)

plt.xlabel("Bond Length (Angstrom)")
plt.ylabel("No. of Pauli Words")
plt.legend()
plt.xticks(distances)
plt.show()


# VQE and ADAPT VQE are both the top ones


# In[16]:


plt.plot(distances, result_1['ansatz_params'], label="VQE", color='green')
plt.plot(distances, result_2['ansatz_params'], label="ADAPT VQE", color='blue')
plt.plot(distances, result_3['ansatz_params'], label="MOD CLUSTER VQE", color='purple')


# ymin = min(np.minimum(result_1["pauli_words"], result_2["pauli_words"]))
# ymax = max(np.maximum(result_1["pauli_words"], result_2["pauli_words"]))
# yticks = np.arange(ymin, ymax, 1)
# plt.yticks(yticks)

plt.xlabel("Bond Length(Angstrom)")
plt.ylabel("No. Trainable Parameters in Ansatz")
plt.legend()
plt.xticks(distances)
plt.show()


# ## Noisy Simulations

# In[17]:


num_trials = 5

start = time.time()
n_result_1, n_result_1_std_dev = run_simulation(molecule,
                                            distances, 
                                            mapper, 
                                            optimizer, 
                                            num_trials, exact_energies=False,
                                            noisy=True)
end = time.time()
print(f'VQE Simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')

# ------------------------------------------------------------------------------------------------------------
start = time.time()
n_result_2, n_result_2_std_dev = run_simulation(molecule, 
                                            distances,
                                            mapper,
                                            optimizer,
                                            num_trials, exact_energies=False,
                                            noisy=True, vqe_var="ADAPT")
end = time.time()
print(f'ADAPT VQE Simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')




# In[18]:


# ------------------------------------------------------------------------------------------------------------
start = time.time()
cluster_optimizer = SLSQP(maxiter=500)
cluster_mapper = ParityMapper()
n_result_3, n_result_3_std_dev = run_simulation(molecule,
                                            distances,
                                            cluster_mapper,
                                            cluster_optimizer,
                                            num_trials, exact_energies=False,
                                            noisy=True, vqe_var="ModCLUSTER")
end = time.time()
print(f'MODULAR CLUSTER VQE Simulation took on average {np.round(((end-start) / 60) / num_trials, 2)} minute(s) to complete \n')


# In[22]:


plt.scatter(distances, exact["exact"], label="Exact Energy",  color='red', marker='x', s=100)

plt.errorbar(distances, n_result_1["vqe"], yerr=n_result_1_std_dev, label="VQE", color='green')
plt.errorbar(distances, n_result_2["vqe"], yerr=n_result_2_std_dev, label="ADAPT VQE", color='blue')
plt.errorbar(distances, n_result_3["vqe"], yerr=n_result_3_std_dev, label="MOD CLUSTER VQE", color='purple')


plt.xlabel("Bond Length (Angstrom)")
plt.ylabel("Energy (au)")
plt.legend()
# plt.xticks(distances)
plt.show()


exact_min = min(exact["exact"])
vqe_min = min(n_result_1["vqe"])
adapt_vqe_min = min(n_result_2["vqe"])
mod_cluster_vqe_min = min(n_result_3["vqe"])


exact_idx = np.argmin(exact["exact"])
vqe_idx = np.argmin(n_result_1["vqe"])
adapt_vqe_idx = np.argmin(n_result_2["vqe"])
mod_cluster_vqe_idx = np.argmin(n_result_3["vqe"])


print(f'{"Min Exact energy:"     :<30} {exact_min:.2f} at distance {(exact_idx * 0.2)+1} angstrom')
print(f'{"Min VQE energy:"       :<30} {vqe_min:.2f} at distance {(vqe_idx * 0.2)+1} angstrom')
print(f'{"Min ADAPT VQE energy:" :<30} {adapt_vqe_min:.2f} at distance {(adapt_vqe_idx * 0.2) +1 } angstrom')
print(f'{"Min MOD CLUSTER VQE energy:" :<30} {mod_cluster_vqe_min:.2f} at distance {(mod_cluster_vqe_idx * 0.2) +1 } angstrom')

