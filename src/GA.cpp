/*
Contributions:
[1] GA operators
	- Selection operators	: Written by Kam Chee Qin
	- Crossover operators	: Written by Bester Loo Man Ting
	- Mutation operators		: Written by Loh Zi Hin
	- Replacement operators	: Written by Koh Jun Jie

[2] Benchmark Functions
	1. Sphere function								: Modified by Kam Chee Qin
	2. Ackley function								: Written by Kam Chee Qin
	3. Rastrigin function							: Written by Loh Zi Hin
	4. Zakharov function 							: Written by Bester Loo Man Ting
	5. Axis Parallel Hyper-Ellipsoid function	: Written by Bester Loo Man Ting
	6. Grienwank function 							: Written by Kam Chee Qin
	7. Sum of Different Powers function			: Written by Koh Jun Jie
	8. Rotated Hyper-Ellipsoid function 		: Written by Kam Chee Qin
	9. Schwefel 2.22 function	 					: Written by Loh Zi Hin
	10. Exponential function 						: Written by Kam Chee Qin

[3] GA Automation										: Written by Kam Chee Qin

[4] Test program for white box testing			: Written by Kam Chee Qin
 */
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <stdio.h>
#include <time.h>
#include <cstring>
#include <iomanip>
#include <math.h>
#include <cmath>
#include <vector>
#include <algorithm>
#define getrandom(min, max) (static_cast<long long>(rand()) * (max - min) / RAND_MAX) + min
#define gen 2000		// number of iterations (number of generations)
#define pSize 40		// number of chromosomes (population size)
#define dimension 30 // number of bits (dimension size)
using namespace std;

double chromosome[pSize][dimension]; // chromosome
double fit[pSize];						 // fitness value for each chromosome
double parentsAndOffsprings[4][dimension];
double parentsAndOffspringsFitness[4];
int selectedParentsIndicesInPop[2];
int curGeneration;
int tournamentSizeForITS = 2;
string outFile = "";
string GADetailsFile = "..\\results\\GAModelsDetails.csv";
ofstream outfileo1;
ofstream GADetailsOutFile;

const double DCP = 0.7;	 // DCP == default crossover probability;
const double DMP = 0.01; // DMP == default mutation probability
const int SELECTION_NO = 4;
const int CROSSOVER_NO = 4;
const int MUTATION_NO = 4;
const int REPLACEMENT_NO = 4;
const int BENCHMARK_FUNC_NO = 10;
const int EXPERIMENT_TO_RUN = 10;
const int ITSIncrementInterval = 400;
const int ITSIncrementSize = 2;

// Benchmark functions
double fitness1(double[]);
double fitness2(double[]);
double fitness3(double[]);
double fitness4(double[]);
double fitness5(double[]);
double fitness6(double[]);
double fitness7(double[]);
double fitness8(double[]);
double fitness9(double[]);
double fitness10(double[]);

// Selection operation techniques
void tournamentSelection();
void rouletteWheelSelection();
void splitRankSelection();
void proposedSelection();
// Crossover operation techniques
void twoPointCrossover();
void shuffleCrossover();
void ringCrossover();
void proposedCrossover();
// Mutation operation techniques
void uniformMutation(double rangeMin, double rangeMax, double rangeDiv);
void randomMutation(double rangeMin, double rangeMax, double rangeDiv);
void invertedDisplacementMutation(double rangeMin, double rangeMax, double rangeDiv);
void proposedMutation(double rangeMin, double rangeMax, double rangeDiv);
// Replacement operation techniques
void weakParentReplacement();
void tournamentReplacement();
void tripleTournamentReplacement();
void proposedReplacement();

typedef double (*FitnessFunc)(double[]);
typedef void (*SelectionOperation)();
typedef void (*CrossoverOperation)();
typedef void (*MutationOperation)(double rangeMin, double rangeMax, double rangeDiv);
typedef void (*ReplacementOperation)();

void generatePopulation(double rangeMin, double rangeMax, double rangeDiv);
void updatePopulationFitness(double (*fitnessFunc)(double[]));
void outputGenerationLFV(ofstream &outFile);
void outputLFVAfterGA(ofstream &outFile);
template <typename T>
void swapFunc(T &val1, T &val2);
bool isUnique(int arr[], int size, int num);

// Array for input domains of benchmark functions
double inputDomains[][3] = {
	 {5120, 5120, 1000},		 // 1. Sphere function
	 {32768, 32768, 1000},	 // 2. Ackley function
	 {5120, 5120, 1000},		 // 3. Rastrigin function
	 {5000, 10000, 1000},	 // 4. Zakharov function
	 {5120, 5120, 1000},		 // 5. Axis Parallel Hyper-Ellipsoid function
	 {600000, 600000, 1000}, // 6. Griewank function
	 {1000, 1000, 1000},		 // 7. Sum of Different Powers function
	 {65536, 65536, 1000},	 // 8. Rotated Hyper-Ellipsoid function
	 {5000, 5000, 1000},		 // 9. Schwefel 2.22 function
	 {1000, 1000, 1000},		 // 10. Exponential function
};

FitnessFunc funcs[] = {
	 fitness1,
	 fitness2,
	 fitness3,
	 fitness4,
	 fitness5,
	 fitness6,
	 fitness7,
	 fitness8,
	 fitness9,
	 fitness10};

SelectionOperation selectionTechs[] = {
	 tournamentSelection,
	 rouletteWheelSelection,
	 splitRankSelection,
	 proposedSelection};

CrossoverOperation crossoverTechs[] = {
	 twoPointCrossover,
	 shuffleCrossover,
	 ringCrossover,
	 proposedCrossover};

MutationOperation mutationTechs[] = {
	 uniformMutation,
	 randomMutation,
	 invertedDisplacementMutation,
	 proposedMutation};

ReplacementOperation replacementTechs[] = {
	 weakParentReplacement,
	 tournamentReplacement,
	 tripleTournamentReplacement,
	 proposedReplacement};

const char *selectionOperations[4] = {"Tournament Selection", "Roulette Wheel Selection", "Split Rank Selection", "Proposed Selection"};
const char *crossoverOperations[4] = {"Two Point Crossover", "Shuffle Crossover", "Ring Crossover", "Proposed Crossover"};
const char *mutationOperations[4] = {"Uniform Mutation", "Random Mutation", "Inverted Displacement Mutation", "Proposed Mutation"};
const char *replacementOperations[4] = {"Weak Parent Replacement", "Tournament Replacement", "Triple Tournament Replacement", "Proposed Replacement"};

int main()
{

	int currentGA = 0, currentFunc = 0, currentExp = 0;
	char currentGAInChar[10];
	char currentFuncInChar[10];
	char currentExpInChar[10];

	srand(time(0));
	GADetailsOutFile.open(GADetailsFile.c_str(), ios::trunc);

	// For each GA model
	for (int i = 0; i < SELECTION_NO; i++)
	{
		for (int j = 0; j < CROSSOVER_NO; j++)
		{
			for (int k = 0; k < MUTATION_NO; k++)
			{
				for (int l = 0; l < REPLACEMENT_NO; l++)
				{
					currentGA += 1;
					currentFunc = 0;

					// Dislay details to terminal and text file
					cout << "Current GA Model: " << currentGA << endl;
					cout << "Current Genetic Operators: "
						  << selectionOperations[i]
						  << " | " << crossoverOperations[j]
						  << " | " << mutationOperations[k]
						  << " | " << replacementOperations[l] << endl;

					GADetailsOutFile << "GA" << currentGA
										  << ", " << selectionOperations[i]
										  << ", " << crossoverOperations[j]
										  << ",  " << mutationOperations[k]
										  << ", " << replacementOperations[l] << endl;
					// For each benchmark function
					for (int m = 0; m < BENCHMARK_FUNC_NO; m++)
					{

						currentFunc += 1;
						currentExp = 0;

						// For each experiment
						for (int n = 0; n < EXPERIMENT_TO_RUN; n++)
						{

							currentExp += 1;
							tournamentSizeForITS = 2; // For incremental tournament selection

							// Specify export location
							sprintf(currentGAInChar, "%d", currentGA);
							sprintf(currentFuncInChar, "%d", currentFunc);
							sprintf(currentExpInChar, "%d", currentExp);
							outFile = "..\\results\\GAModel" + string(currentGAInChar) + "BenchmarkFunc" + string(currentFuncInChar) + "Exp" + string(currentExpInChar) + ".txt";
							outfileo1.open(outFile.c_str(), ios::trunc);

							// CPU Time
							clock_t start, end;
							start = clock();

							// Generate Population
							generatePopulation(inputDomains[m][0], inputDomains[m][1], inputDomains[m][2]);

							// Fitness Evaluation
							updatePopulationFitness(funcs[m]);

							// Termination Criteria (Maximum Generation)
							for (curGeneration = 0; curGeneration < gen; curGeneration++)
							{

								// Selection Operation
								selectionTechs[i]();
								parentsAndOffspringsFitness[0] = funcs[m](parentsAndOffsprings[0]);
								parentsAndOffspringsFitness[1] = funcs[m](parentsAndOffsprings[1]);

								// Crossover Operation
								crossoverTechs[j]();

								// MutationOperation
								mutationTechs[k](inputDomains[m][0], inputDomains[m][1], inputDomains[m][2]);
								parentsAndOffspringsFitness[2] = funcs[m](parentsAndOffsprings[2]);
								parentsAndOffspringsFitness[3] = funcs[m](parentsAndOffsprings[3]);

								// Replacement Operation (Random Replacement)
								replacementTechs[l]();

								// Output the lowest fitness value of current generation to txt file
								outputGenerationLFV(outfileo1);
							}

							// Output the chromosome with lowest fitness value of population after GA terminates
							outputLFVAfterGA(outfileo1);
							outfileo1 << endl;

							// Display the execution time for this experiment in txt file
							end = clock();
							outfileo1 << (double)(end - start) / CLOCKS_PER_SEC << "\n\n";
							outfileo1.close();
						}
					}
				}
			}
		}
	}
	GADetailsOutFile.close();
	cout << "Execution Finished ... " << endl;
	return 0;
}
//------------------------------------------------------------------------------------------------------------------------------
// Fitness Function
//------------------------------------------------------------------------------------------------------------------------------
double fitness1(double a[])
{
	// 1. Sphere function [-5.12, 5.12]
	// Modified by Kam Chee Qin

	double result = 0;
	for (int i = 0; i < dimension; i++)
	{
		result += pow(a[i], 2);
	}
	return result;
}

double fitness2(double a[])
{
	// 2. Ackley function [-32.768, 32.768]
	// Written by Kam Chee Qin

	double result = 0, x1 = 0, x2 = 0;
	for (int i = 0; i < dimension; i++)
	{
		x1 += pow(a[i], 2);
		x2 += cos(2 * M_PI * a[i]);
	}
	result = -20 * exp(-0.2 * sqrt(x1 / dimension)) - exp(x2 / dimension) + 20 + exp(1);
	return result;
}

double fitness3(double a[])
{
	// 3. Rastrigin function [-5.12, 5.12]
	// Written by Loh Zi Hin

	double result = 0, x1 = 0;
	for (int i = 0; i < dimension; i++)
	{
		x1 += pow(a[i], 2) - 10 * cos(2 * M_PI * a[i]);
	}
	result = 10 * dimension + x1;
	return result;
}

double fitness4(double a[])
{
	// 4. Zakharov function [-5,10]
	// Written by Bester Loo Man Ting

	double result = 0, x1 = 0, x2 = 0;
	for (int j = 0; j < dimension; j++)
	{
		x1 += pow(a[j], 2);
		x2 += (j + 1) * a[j];
	}
	result = x1 + pow(x2 / 2, 2) + pow(x2 / 2, 4);
	return result;
}

double fitness5(double a[])
{
	// 5. Axis Parallel Hyper-Ellipsoid function [-5.12, 5.12]
	// Written by Bester Loo Man Ting

	double result = 0;
	for (int j = 0; j < dimension; j++)
	{
		result += (j + 1) * pow(a[j], 2);
	}
	return result;
}

double fitness6(double a[])
{
	// 6. Grienwank function [-600, 600]
	// Written by Kam Chee Qin
	double result = 0, x1 = 0, x2 = 1.0;
	for (int j = 0; j < dimension; j++)
	{
		x1 += pow(a[j], 2);
		x2 *= cos(a[j] / sqrt(j + 1));
	}
	result = x1 / 4000.0 - x2 + 1;
	return result;
}

double fitness7(double a[])
{
	// 7. Sum of Different Powers function [-1, 1]
	// Written by Koh Jun Jie

	double result = 0;
	for (int j = 0; j < dimension; j++)
	{
		result += pow(fabs(a[j]), j + 2);
	}
	return result;
}

double fitness8(double a[])
{
	// 8. Rotated Hyper-Ellipsoid function [-65.536, 65.536]
	// Written by Kam Chee Qin

	double result = 0;
	for (int i = 1; i <= dimension; i++)
	{
		for (int j = 1; j <= i; j++)
		{
			result += pow(a[j - 1], 2);
		}
	}
	return result;
}

double fitness9(double a[])
{
	// 9. Schwefel 2.22 function [-5,5]
	// Written by Loh Zi Hin

	double result = 0, x1 = 0, x2 = 1.0;
	for (int j = 0; j < dimension; j++)
	{
		x1 += fabs(a[j]);
		x2 *= fabs(a[j]);
	}
	result = x1 + x2;
	return result;
}

double fitness10(double a[])
{
	// 10. Exponential function [-1, 1]
	// Written by Kam Chee Qin

	double result = 0, x1 = 0;
	for (int i = 0; i < dimension; i++)
	{
		x1 += pow(a[i], 2);
	}
	result = -exp(-0.5 * x1);
	return result;
}

//------------------------------------------------------------------------------------------------------------------------------
// Selection Operations
void tournamentSelection()
{
	// Binary tournament selection is used
	int contestant1 = 0, contestant2 = 0;
	int parent1 = 0, parent2 = 0;

	contestant1 = rand() % pSize;
	contestant2 = rand() % pSize;
	parent1 = fit[contestant1] < fit[contestant2] ? contestant1 : contestant2;
	do
	{
		do
		{
			contestant1 = rand() % pSize;
			contestant2 = rand() % pSize;
		} while (contestant1 == contestant2);
		parent2 = fit[contestant1] < fit[contestant2] ? contestant1 : contestant2;
	} while (parent1 == parent2);
	selectedParentsIndicesInPop[0] = parent1;
	selectedParentsIndicesInPop[1] = parent2;
	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[parent1][i];
		parentsAndOffsprings[1][i] = chromosome[parent2][i];
	}
}

void rouletteWheelSelection()
{
	// Step 0: Initialize a dictionary-like structure to store indices and fitness values of chromosomes
	double chromosomesDict[pSize][3];
	for (int i = 0; i < pSize; i++)
	{
		chromosomesDict[i][0] = i;		  // Col 1 == Index of chromosome
		chromosomesDict[i][1] = fit[i]; // Col 2 == Fitness value of chromosome
		chromosomesDict[i][2] = 0;		  // Col 3 == Probability of the chromosome being selected
	}

	// Step 1: Sort the chromosomes based on the descending order of fitness value
	for (int i = 0; i < pSize - 1; i++)
	{
		for (int j = 0; j < pSize - 1 - i; j++)
		{
			if (chromosomesDict[j][1] < chromosomesDict[j + 1][1])
			{
				int tempIndex = chromosomesDict[j][0];
				double tempFitVal = chromosomesDict[j][1];
				chromosomesDict[j][0] = chromosomesDict[j + 1][0];
				chromosomesDict[j][1] = chromosomesDict[j + 1][1];
				chromosomesDict[j + 1][0] = tempIndex;
				chromosomesDict[j + 1][1] = tempFitVal;
			}
		}
	}

	// Step 2: Assign the probability of a chromosome being selected
	// Since we are focusing on minimization problem, the larger the fitness value, the smaller the probability of being selected
	for (int i = 0; i < pSize; i++)
	{
		chromosomesDict[i][2] = (i + 1) / (pSize * (pSize + 1) / 2.0);
	}

	// Step 3: Apply roulette-wheel selection as the sampling scheme for mating process
	double cumulativeProb;
	double randVal1 = static_cast<double>(rand()) / RAND_MAX, randVal2 = 0;
	int parent1, parent2;
	bool parent1Chosen = false, parent2Chosen = false;
	do
	{
		cumulativeProb = 0;
		randVal2 = static_cast<double>(rand()) / RAND_MAX;
		for (int i = 0; i < pSize; i++)
		{
			cumulativeProb += chromosomesDict[i][2];
			if (!parent1Chosen && cumulativeProb >= randVal1)
			{
				parent1 = i;
				parent1Chosen = true;
			}

			if (!parent2Chosen && cumulativeProb >= randVal2)
			{
				parent2 = i;
				parent2Chosen = true;
			}

			if (parent1Chosen && parent2Chosen)
			{
				break;
			}
		}
		if (parent1 == parent2)
		{
			parent1Chosen = false;
			parent2Chosen = false;
		}
	} while (parent1 == parent2);
	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[parent1][i];
		parentsAndOffsprings[1][i] = chromosome[parent2][i];
	}
	selectedParentsIndicesInPop[0] = parent1;
	selectedParentsIndicesInPop[1] = parent2;
}

void splitRankSelection()
{
	// Step 0: Initialize a dictionary-like structure to store indices and fitness values of chromosomes
	double chromosomesDict[pSize][3];
	for (int i = 0; i < pSize; i++)
	{
		chromosomesDict[i][0] = i;		  // Col 1 == Index of chromosome
		chromosomesDict[i][1] = fit[i]; // Col 2 == Fitness value of chromosome
		chromosomesDict[i][2] = 0;		  // Col 3 == Probability of the chromosome being selected
	}

	// Step 1: Sort the chromosomes from worst to best according to their fitness values
	for (int i = 0; i < pSize - 1; i++)
	{
		for (int j = 0; j < pSize - 1 - i; j++)
		{
			if (chromosomesDict[j][1] < chromosomesDict[j + 1][1])
			{
				int tempIndex = chromosomesDict[j][0];
				double tempFitVal = chromosomesDict[j][1];
				chromosomesDict[j][0] = chromosomesDict[j + 1][0];
				chromosomesDict[j][1] = chromosomesDict[j + 1][1];
				chromosomesDict[j + 1][0] = tempIndex;
				chromosomesDict[j + 1][1] = tempFitVal;
			}
		}
	}

	// Step 2: Assign the probability of a chromosome being selected
	// 	For the first half of the chromosomes, the probability of being selected p(i) is
	//			(λ−)(8i / (k (k + 2)))
	// 	For the second half of the chromosomes, the probability of being selected p(i) is
	//			(λ+)(8i / (k (3k + 2)))
	// 	Where λ− + λ+ = 1,  λ− ≥ 0, and k == population size
	int threshold = pSize / 2;
	double par1 = 0.3, par2 = 1 - par1; // par1 == λ−; par2 == λ+
	for (int i = 0; i < pSize; i++)
	{
		if (i < threshold)
		{
			chromosomesDict[i][2] = par1 * (8.0 * (i + 1) / (pSize * (pSize + 2)));
		}
		else
		{
			chromosomesDict[i][2] = par2 * (8.0 * (i + 1) / (pSize * (3 * pSize + 2)));
		}
	}

	// Step 3: Apply roulette-wheel selection as the sampling scheme for mating process
	double cumulativeProb;
	double randVal1 = static_cast<double>(rand()) / RAND_MAX, randVal2 = 0;
	int parent1, parent2;
	bool parent1Chosen = false, parent2Chosen = false;
	do
	{
		cumulativeProb = 0;
		randVal2 = static_cast<double>(rand()) / RAND_MAX;
		for (int i = 0; i < pSize; i++)
		{
			cumulativeProb += chromosomesDict[i][2];
			if (!parent1Chosen && cumulativeProb >= randVal1)
			{
				parent1 = i;
				parent1Chosen = true;
			}

			if (!parent2Chosen && cumulativeProb >= randVal2)
			{
				parent2 = i;
				parent2Chosen = true;
			}

			if (parent1Chosen && parent2Chosen)
			{
				break;
			}
		}
		if (parent1 == parent2)
		{
			parent1Chosen = false;
			parent2Chosen = false;
		}
	} while (parent1 == parent2);
	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[parent1][i];
		parentsAndOffsprings[1][i] = chromosome[parent2][i];
	}
	selectedParentsIndicesInPop[0] = parent1;
	selectedParentsIndicesInPop[1] = parent2;
}

void proposedSelection()
{
	// Step 1: Determine the tournament size
	if (curGeneration % ITSIncrementInterval == 0)
	{
		tournamentSizeForITS += ITSIncrementSize; // The minimum tournament size would be 4
	}

	// Step 2: Select the contestants for tournament
	vector<vector<double>> contestants(tournamentSizeForITS, vector<double>(2));
	int contestantIndices[tournamentSizeForITS];

	for (int i = 0; i < tournamentSizeForITS; i++)
	{
		contestants[i][0] = -1; // Col 1 == index
		contestants[i][1] = -1; // Col 2 == fitness value
		contestantIndices[i] = -1;
	}

	for (int i = 0; i < tournamentSizeForITS; i++)
	{
		int randIndex = rand() % pSize;
		for (; !isUnique(contestantIndices, tournamentSizeForITS, randIndex);)
		{
			randIndex = rand() % pSize;
		}
		contestants[i][0] = randIndex;
		contestants[i][1] = fit[randIndex];
		contestantIndices[i] = randIndex;
	}

	// Step 3: Sort the contestants in ascending order
	for (int i = 0; i < tournamentSizeForITS - 1; i++)
	{
		for (int j = 0; j < tournamentSizeForITS - 1 - i; j++)
		{
			if (contestants[j][1] > contestants[j + 1][1])
			{
				int tempIndex = contestants[j][0];
				double tempFitVal = contestants[j][1];
				contestants[j][0] = contestants[j + 1][0];
				contestants[j][1] = contestants[j + 1][1];
				contestants[j + 1][0] = tempIndex;
				contestants[j + 1][1] = tempFitVal;
			}
		}
	}

	// Step 4: Select the first two elements in the sorted array
	selectedParentsIndicesInPop[0] = contestants[0][0];
	selectedParentsIndicesInPop[1] = contestants[1][0];

	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[selectedParentsIndicesInPop[0]][i];
		parentsAndOffsprings[1][i] = chromosome[selectedParentsIndicesInPop[1]][i];
	}
}

//------------------------------------------------------------------------------------------------------------------------------
// Crossover Operations
void twoPointCrossover()
{
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	if (genCrossProb <= DCP)
	{
		int half = dimension / 2;
		int firstPoint = getrandom(1, half - 1);
		int secPoint = getrandom(half, dimension - 2);
		for (int iter = 0; iter < firstPoint; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[0][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[1][iter];
		}
		for (int iter = firstPoint; iter <= secPoint; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[1][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[0][iter];
		}
		for (int iter = secPoint + 1; iter < dimension; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[0][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[1][iter];
		}
	}
	else
	{
		for (int iter = 0; iter < dimension; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[0][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[1][iter];
		}
	}
}

void shuffleCrossover()
{
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	if (genCrossProb <= DCP)
	{
		int crossoverPoint = getrandom(1, dimension - 2);
		int indicesArr[dimension] = {0};
		// Track the indices of child arrays
		for (int i = 0; i < dimension; i++)
		{
			indicesArr[i] = i;
		}
		// Perform shuffling on the indices array
		for (int i = 0; i < dimension; i++)
		{
			int randVal = rand() % dimension;
			if (i != randVal)
			{
				swapFunc(indicesArr[i], indicesArr[randVal]);
			}
		}
		// Perform single-point crossover on the childs
		for (int j = 0; j < crossoverPoint; j++)
		{
			parentsAndOffsprings[2][j] = parentsAndOffsprings[0][indicesArr[j]];
			parentsAndOffsprings[3][j] = parentsAndOffsprings[1][indicesArr[j]];
		}
		for (int j = crossoverPoint; j < dimension; j++)
		{
			parentsAndOffsprings[2][j] = parentsAndOffsprings[1][indicesArr[j]];
			parentsAndOffsprings[3][j] = parentsAndOffsprings[0][indicesArr[j]];
		}
		// Unshuffle the child arrays
		for (int i = 0; i < dimension - 1; i++)
		{
			for (int j = 0; j < dimension - i - 1; j++)
			{
				if (indicesArr[j] > indicesArr[j + 1])
				{
					swapFunc(indicesArr[j], indicesArr[j + 1]);
					swapFunc(parentsAndOffsprings[2][j], parentsAndOffsprings[2][j + 1]);
					swapFunc(parentsAndOffsprings[3][j], parentsAndOffsprings[3][j + 1]);
				}
			}
		}
	}
	else
	{
		for (int j = 0; j < dimension; j++)
		{
			parentsAndOffsprings[2][j] = parentsAndOffsprings[0][j];
			parentsAndOffsprings[3][j] = parentsAndOffsprings[1][j];
		}
	}
}

void ringCrossover()
{
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	if (genCrossProb <= DCP)
	{
		// Step 1: Form the ring
		double ring[dimension * 2];
		for (int i = 0; i < dimension; i++)
		{
			ring[i] = parentsAndOffsprings[0][i];
			ring[i + dimension] = parentsAndOffsprings[1][i];
		}
		// Step 2: Cut the ring
		int cutPoint = getrandom(1, dimension - 2); // Ensure that generated offsprings wont be the same as parents
		for (int i = 0; i < dimension; i++)
		{
			int currentIndex1 = cutPoint + i;
			int currentIndex2 = (cutPoint - i - 1 + (dimension * 2)) % (dimension * 2);
			parentsAndOffsprings[2][i] = ring[currentIndex1]; // Clockwise offspring
			parentsAndOffsprings[3][i] = ring[currentIndex2]; // Anticlockwise offspring
		}
	}
	else
	{
		for (int iter = 0; iter < dimension; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[0][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[1][iter];
		}
	}
}

void proposedCrossover()
{
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	double probArr[dimension];
	if (genCrossProb <= DCP)
	{
		const int n = 6;
		int nPtArr[n - 1];

		for (int i = 0; i < n; i++)
		{
			nPtArr[i] = (i + 1) * dimension / n;
		}
		// CO
		for (int i = 0; i < nPtArr[0]; i++)
		{
			parentsAndOffsprings[2][i] = parentsAndOffsprings[0][i];
			parentsAndOffsprings[3][i] = parentsAndOffsprings[1][i];
		}
		for (int i = 0; i < n - 2; i++)
		{
			if (i % 2 == 0)
			{
				for (int j = nPtArr[i]; j < nPtArr[i + 1]; j++)
				{
					parentsAndOffsprings[2][j] = parentsAndOffsprings[1][j];
					parentsAndOffsprings[3][j] = parentsAndOffsprings[0][j];
				}
			}
			else
			{
				for (int j = nPtArr[i]; j < nPtArr[i + 1]; j++)
				{
					parentsAndOffsprings[2][j] = parentsAndOffsprings[0][j];
					parentsAndOffsprings[3][j] = parentsAndOffsprings[1][j];
				}
			}
		}
		for (int i = nPtArr[n - 2]; i < dimension; i++)
		{
			parentsAndOffsprings[2][i] = parentsAndOffsprings[1][i];
			parentsAndOffsprings[3][i] = parentsAndOffsprings[0][i];
		}
		for (int i = 0; i < dimension; i++)
		{
			double randVal = static_cast<double>(rand()) / RAND_MAX;
			probArr[i] = randVal;
		}
		for (int i = 0; i < dimension; i++)
		{
			if (probArr[i] >= 0.7)
			{
				swapFunc(parentsAndOffsprings[2][i], parentsAndOffsprings[3][i]);
			}
		}
	}
	else
	{
		for (int iter = 0; iter < dimension; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[0][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[1][iter];
		}
	}
}

//------------------------------------------------------------------------------------------------------------------------
// Mutation Operations
void uniformMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	double value1 = 0, value2 = 0, gmp = 0;
	for (int i = 0; i < dimension; i++)
	{
		gmp = static_cast<double>(rand()) / RAND_MAX;
		if (gmp <= DMP)
		{
			value1 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			while (value1 == value2)
			{
				value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			}
			parentsAndOffsprings[2][i] = value1;
			parentsAndOffsprings[3][i] = value2;
		}
	}
}

void randomMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	double gmp = 0;
	const int MAX_MUTATION = 5;
	int mutationIndices[MAX_MUTATION];
	// Generate an array with unique positions to be mutate
	for (int i = 0; i < MAX_MUTATION; i++)
	{
		int mutationIndex = rand() % dimension;
		for (; !isUnique(mutationIndices, i + 1, mutationIndex);)
		{
			mutationIndex = rand() % dimension;
		}
		mutationIndices[i] = mutationIndex;
	}
	// Determine whether to mutate
	for (int i = 0; i < MAX_MUTATION; i++)
	{
		gmp = static_cast<double>(rand()) / RAND_MAX;
		if (gmp <= DMP)
		{
			int indexToMutate = rand() % dimension;
			parentsAndOffsprings[2][mutationIndices[i]] = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			parentsAndOffsprings[3][mutationIndices[i]] = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
		}
	}
}

void invertedDisplacementMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	// Step 1: Perform inverted mutation
	int startIndex = rand() % dimension;
	int endIndex;
	int temp1, temp2; // For inverting purpose
	do
	{
		endIndex = rand() % dimension;
	} while (abs(startIndex - endIndex) < 2); // Ensure that there is at least one element between start and end indices

	if (startIndex > endIndex)
	{
		swapFunc(startIndex, endIndex);
	}
	for (int i = 2; i < 4; i++)
	{
		temp1 = startIndex;
		temp2 = endIndex;
		while (++temp1 < --temp2)
		{
			swapFunc(parentsAndOffsprings[i][temp1], parentsAndOffsprings[i][temp2]); // Start and end indices are not included in the swapping process
		}
	}

	// Step 2: Perform displacement
	if (startIndex != 0 || endIndex != dimension - 1) // Do not perform displacement when there is no space for displacement
	{
		int displacementPosition;
		do
		{
			displacementPosition = rand() % dimension;
		} while (displacementPosition >= startIndex && displacementPosition <= endIndex);
		if (displacementPosition < startIndex)
		{
			rotate(parentsAndOffsprings[2] + displacementPosition, parentsAndOffsprings[2] + startIndex + 1, parentsAndOffsprings[2] + endIndex);
			rotate(parentsAndOffsprings[3] + displacementPosition, parentsAndOffsprings[3] + startIndex + 1, parentsAndOffsprings[3] + endIndex);
		}
		else
		{
			rotate(parentsAndOffsprings[2] + startIndex + 1, parentsAndOffsprings[2] + endIndex, parentsAndOffsprings[2] + displacementPosition + 1);
			rotate(parentsAndOffsprings[3] + startIndex + 1, parentsAndOffsprings[3] + endIndex, parentsAndOffsprings[3] + displacementPosition + 1);
		}
	}
}

void proposedMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	// Step 1: Perform uniform mutation
	double value1 = 0, value2 = 0, gmp = 0;
	for (int i = 0; i < dimension; i++)
	{
		gmp = static_cast<double>(rand()) / RAND_MAX;
		if (gmp <= DMP)
		{
			value1 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			while (value1 == value2)
			{
				value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			}
			parentsAndOffsprings[2][i] = value1;
			parentsAndOffsprings[3][i] = value2;
		}
	}
	// Step 2: Perform interchange mutation
	int inter1 = rand() % dimension;
	int inter2 = rand() % dimension;
	while (inter1 == inter2)
	{
		inter2 = rand() % dimension;
	}
	swapFunc(parentsAndOffsprings[2][inter1], parentsAndOffsprings[2][inter2]);
	swapFunc(parentsAndOffsprings[3][inter1], parentsAndOffsprings[3][inter2]);
}
//------------------------------------------------------------------------------------------------------------------------
// Replacement Operations

void randomReplacement()
{
	int rp1 = 0, rp2 = 0;
	do
	{
		rp1 = getrandom(0, 3);
		rp2 = getrandom(0, 3);
	} while (rp1 == rp2);

	for (int j = 0; j < dimension; j++)
	{
		chromosome[selectedParentsIndicesInPop[0]][j] = parentsAndOffsprings[rp1][j];
		chromosome[selectedParentsIndicesInPop[1]][j] = parentsAndOffsprings[rp2][j];
	}

	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[rp1];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[rp2];
}

void weakParentReplacement()
{
	double firstLowestChromoFitness = pow(999, 30);
	double secondLowestChromoFitness = pow(999, 30);
	int firstLowestIndex = -1;
	int secondLowestIndex = -1;
	for (int i = 0; i < 4; i++)
	{
		if (parentsAndOffspringsFitness[i] < firstLowestChromoFitness)
		{
			secondLowestChromoFitness = firstLowestChromoFitness;
			firstLowestChromoFitness = parentsAndOffspringsFitness[i];
			secondLowestIndex = firstLowestIndex;
			firstLowestIndex = i;
		}
		else if (parentsAndOffspringsFitness[i] <= secondLowestChromoFitness)
		{
			secondLowestChromoFitness = parentsAndOffspringsFitness[i];
			secondLowestIndex = i;
		}
	}
	for (int i = 0; i < dimension; i++)
	{
		chromosome[selectedParentsIndicesInPop[0]][i] = parentsAndOffsprings[firstLowestIndex][i];
		chromosome[selectedParentsIndicesInPop[1]][i] = parentsAndOffsprings[secondLowestIndex][i];
	}

	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[firstLowestIndex];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[secondLowestIndex];
}

void tournamentReplacement()
{
	int contestant1 = 0, contestant2 = 0;
	int newChromo1 = 0, newChromo2 = 0;

	contestant1 = rand() % 4;
	do
	{
		contestant2 = rand() % 4;
	} while (contestant1 == contestant2);
	newChromo1 = parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant2] ? contestant1 : contestant2;
	do
	{
		contestant1 = rand() % 4;
		do
		{
			contestant2 = rand() % 4;
		} while (contestant1 == contestant2);
		newChromo2 = parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant2] ? contestant1 : contestant2;
	} while (newChromo1 == newChromo2);
	for (int i = 0; i < dimension; i++)
	{
		chromosome[selectedParentsIndicesInPop[0]][i] = parentsAndOffsprings[newChromo1][i];
		chromosome[selectedParentsIndicesInPop[1]][i] = parentsAndOffsprings[newChromo2][i];
	}
	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[newChromo1];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[newChromo2];
}

void tripleTournamentReplacement()
{
	int contestant1 = 0, contestant2 = 0, contestant3 = 0;
	int newChromo1 = 0, newChromo2 = 0;
	contestant1 = rand() % 4;
	do
	{
		contestant2 = rand() % 4;
		contestant3 = rand() % 4;
	} while (contestant1 == contestant2 || contestant2 == contestant3 || contestant1 == contestant3);
	newChromo1 = (parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant2] &&
					  parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant3])
						  ? contestant1
					 : (parentsAndOffspringsFitness[contestant2] < parentsAndOffspringsFitness[contestant1] &&
						 parentsAndOffspringsFitness[contestant2] < parentsAndOffspringsFitness[contestant3])
						  ? contestant2
						  : contestant3;
	do
	{
		contestant1 = rand() % 4;
		do
		{
			contestant2 = rand() % 4;
			contestant3 = rand() % 4;
		} while (contestant1 == contestant2 || contestant2 == contestant3 || contestant1 == contestant3);
		newChromo2 = (parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant2] &&
						  parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant3])
							  ? contestant1
						 : (parentsAndOffspringsFitness[contestant2] < parentsAndOffspringsFitness[contestant1] &&
							 parentsAndOffspringsFitness[contestant2] < parentsAndOffspringsFitness[contestant3])
							  ? contestant2
							  : contestant3;

	} while (newChromo1 == newChromo2);

	for (int i = 0; i < dimension; i++)
	{
		chromosome[selectedParentsIndicesInPop[0]][i] = parentsAndOffsprings[newChromo1][i];
		chromosome[selectedParentsIndicesInPop[1]][i] = parentsAndOffsprings[newChromo2][i];
	}
	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[newChromo1];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[newChromo2];
}

void proposedReplacement()
{
	int newParent1 = 0, newParent2 = 0;
	int parent1 = 0, parent2 = 1;
	int child1 = 2, child2 = 3;

	newParent1 = parentsAndOffspringsFitness[parent1] < parentsAndOffspringsFitness[parent2] ? parent1 : parent2;
	newParent2 = parentsAndOffspringsFitness[child1] < parentsAndOffspringsFitness[child2] ? child1 : child2;
	for (int i = 0; i < dimension; i++)
	{
		chromosome[selectedParentsIndicesInPop[0]][i] = parentsAndOffsprings[newParent1][i];
		chromosome[selectedParentsIndicesInPop[1]][i] = parentsAndOffsprings[newParent2][i];
	}
	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[newParent1];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[newParent2];
}
//------------------------------------------------------------------------------------------------------------------------

void generatePopulation(double rangeMin, double rangeMax, double rangeDiv)
{

	double r = 0;
	for (int i = 0; i < pSize; i++)
	{
		// Generate population with n = pSize
		for (int j = 0; j < dimension; j++)
		{
			// Initialize the dimension values of each chromosome
			r = getrandom(-rangeMin, rangeMax);
			r /= rangeDiv;
			chromosome[i][j] = r;
		}
	}
}

//------------------------------------------------------------------------------------------------------------------------------

void updatePopulationFitness(double (*fitnessFunc)(double[]))
{
	for (int i = 0; i < pSize; i++)
	{
		fit[i] = fitnessFunc(chromosome[i]);
	}
}

//------------------------------------------------------------------------------------------------------------------------------

void outputGenerationLFV(ofstream &outFile)
{
	double lFv = pow(999, 30);
	for (int j = 0; j < pSize; j++)
	{
		if (fit[j] < lFv)
		{
			lFv = fit[j];
		}
	}
	outFile << setprecision(6) << lFv << endl;
}

//------------------------------------------------------------------------------------------------------------------------------

void outputLFVAfterGA(ofstream &outFile)
{
	int lFvIndex = 0;
	double lFv = pow(999, 30);

	for (int j = 0; j < pSize; j++)
	{
		if (fit[j] < lFv)
		{
			lFv = fit[j];
			lFvIndex = j;
		}
	}
	outFile << endl
			  << endl;
	for (int j = 0; j < dimension; j++)
	{
		outFile << setprecision(6) << chromosome[lFvIndex][j] << "\n";
	}
}
//------------------------------------------------------------------------------------------------------------------------------

template <typename T>
void swapFunc(T &val1, T &val2)
{
	T temp = val1;
	val1 = val2;
	val2 = temp;
}

//------------------------------------------------------------------------------------------------------------------------------

bool isUnique(int arr[], int size, int num)
{
	for (int i = 0; i < size; i++)
	{
		if (arr[i] == num)
		{
			return false;
		}
	}
	return true;
}
