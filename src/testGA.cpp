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
#define pSize 10	  // number of chromosomes (population size)
#define dimension 8 // number of bits (dimension size)
using namespace std;

double chromosome[pSize][dimension]; // chromosome
double fit[pSize];						 // fitness value for each chromosome
double parentsAndOffsprings[4][dimension];
double parentsAndOffspringsFitness[4];
int selectedParentsIndicesInPop[2];
int curGeneration;
int tournamentSizeForITS = 2;

const double DCP = 0.7; // DCP == default crossover probability;
const double DMP = 0.5; // DMP == default mutation probability
const int ITSIncrementInterval = 1;
const int ITSIncrementSize = 2;

// Benchmark functions
double fitness1(double[]);

// Selection operation techniques
void tournamentSelection();
void rouletteWheelSelection();
void splitRankedSelection();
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

void generatePopulation(double rangeMin, double rangeMax, double rangeDiv);
void updatePopulationFitness(double (*fitnessFunc)(double[]));
void outputGenerationLFV(ofstream &outFile);
void outputLFVAfterGA(ofstream &outFile);
void showChromo();
void showChromoFtiness();
void showParentsAndOffsprings();
void showParentAndOffspringGenes();
template <typename T>
void swapFunc(T &val1, T &val2);
bool isUnique(int arr[], int size, int num);

int main()
{
	// Initialization
	int rangeMin = 5120, rangeMax = 5120, rangeDiv = 1000;

	srand(time(0));
	cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
	cout << "Generating population... " << endl;
	cout << "Fitness function\t: Sphere function" << endl;
	cout << "Expected domain value\t: [-5.12, 5.12]" << endl;
	cout << "Population size\t\t: " << pSize << endl;
	cout << "Number of dimensions\t: " << dimension << endl;
	cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
	generatePopulation(rangeMin, rangeMax, rangeDiv);
	cin.get();
	showChromo();
	cin.get();

	for (curGeneration = 0; curGeneration < 2; curGeneration++)
	{
		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		cout << "Current generation: " << curGeneration + 1 << endl;
		cout << "Evaluating chromosomes' fitness values... " << endl;
		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		updatePopulationFitness(fitness1);
		showChromoFtiness();
		cin.get();

		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		cout << "Performing selection operation... " << endl;
		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		proposedSelection();
		parentsAndOffspringsFitness[0] = fitness1(parentsAndOffsprings[0]);
		parentsAndOffspringsFitness[1] = fitness1(parentsAndOffsprings[1]);
		cin.get();

		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		cout << "Performing crossover operation... " << endl;
		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		shuffleCrossover();
		cin.get();

		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		cout << "Performing mutation operation... " << endl;
		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		proposedMutation(rangeMin, rangeMax, rangeDiv);
		parentsAndOffspringsFitness[2] = fitness1(parentsAndOffsprings[2]);
		parentsAndOffspringsFitness[3] = fitness1(parentsAndOffsprings[3]);
		cin.get();

		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		cout << "Performing replacement operation... " << endl;
		cout << "/---------------------------------------------------------------------------------------------------------------------/" << endl;
		proposedReplacement();
		cin.get();
	}
	cout << "Execution finished... " << endl;
	cin.get();
	return 0;
}

//------------------------------------------------------------------------------------------------------------------------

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

//------------------------------------------------------------------------------------------------------------------------
// Selection Operations
void tournamentSelection()
{
	cout << "Tournament selection is used (binary)" << endl;
	// Binary tournament selection is used
	int contestant1 = 0, contestant2 = 0;
	int parent1 = 0, parent2 = 0;

	contestant1 = rand() % pSize;
	contestant2 = rand() % pSize;
	parent1 = fit[contestant1] < fit[contestant2] ? contestant1 : contestant2;
	cout << "Tournament 1: " << endl;
	cout << "Contestant 1: Chromosome " << contestant1 << ";\tFitness value: " << fit[contestant1] << endl;
	cout << "Contestant 2: Chromosome " << contestant2 << ";\tFitness value: " << fit[contestant2] << endl;
	cout << "Parent 1: Chomosome " << parent1 << ";\t\tFitness value: " << fit[parent1] << endl;
	cout << endl;
	do
	{
		do
		{
			contestant1 = rand() % pSize;
			contestant2 = rand() % pSize;
		} while (contestant1 == contestant2);
		parent2 = fit[contestant1] < fit[contestant2] ? contestant1 : contestant2;
		cout << "Tournament 2: " << endl;
		cout << "Contestant 1: Chromosome " << contestant1 << ";\tFitness value: " << fit[contestant1] << endl;
		cout << "Contestant 2: Chromosome " << contestant2 << ";\tFitness value: " << fit[contestant2] << endl;
		cout << "Parent 2: Chomosome " << parent2 << ";\t\tFitness value: " << fit[parent2] << endl;
		cout << endl;
	} while (parent1 == parent2);
	selectedParentsIndicesInPop[0] = parent1;
	selectedParentsIndicesInPop[1] = parent2;

	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[parent1][i];
		parentsAndOffsprings[1][i] = chromosome[parent2][i];
	}
	cout << "Parent 1: Chomosome " << selectedParentsIndicesInPop[0] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[0]] << endl;
	cout << "Parent 2: Chomosome " << selectedParentsIndicesInPop[1] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[1]] << endl;
}

void rouletteWheelSelection()
{
	cout << "Roulette wheel selection is used" << endl;
	// Step 0: Initialize a dictionary-like structure to store indices and fitness values of chromosomes
	cout << "Step 0: Initialize a dictionary-like structure to store indices and fitness values of chromosomes" << endl;
	double chromosomesDict[pSize][3];
	for (int i = 0; i < pSize; i++)
	{
		chromosomesDict[i][0] = i;		  // Col 1 == Index of chromosome
		chromosomesDict[i][1] = fit[i]; // Col 2 == Fitness value of chromosome
		chromosomesDict[i][2] = 0;		  // Col 3 == Probability of the chromosome being selected
		cout << "Chromosome " << chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
	}
	cout << endl;

	// Step 1: Sort the chromosomes based on the descending order of fitness value
	cout << "Step 1: Sort the chromosomes based on the descending order of fitness value" << endl;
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
	for (int i = 0; i < pSize; i++)
	{
		cout << "Chromosome " << (int)chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
	}
	cout << endl;

	// Step 2: Assign the probability of a chromosome being selected
	// Since we are focusing on minimization problem, the larger the fitness value, the smaller the probability of being selected
	cout << "Step 2: Assign the probability of a chromosome being selected" << endl;
	for (int i = 0; i < pSize; i++)
	{
		chromosomesDict[i][2] = (i + 1) / (pSize * (pSize + 1) / 2.0);
		cout << "Chromosome " << (int)chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
	}
	cout << endl;

	// Step 3: Apply roulette-wheel selection as the sampling scheme for mating process
	cout << "Step 3: Apply roulette-wheel selection as the sampling scheme for mating process" << endl;
	double cumulativeProb;
	double randVal1 = static_cast<double>(rand()) / RAND_MAX, randVal2 = 0;
	int parent1, parent2;
	bool parent1Chosen = false, parent2Chosen = false;
	do
	{
		cumulativeProb = 0;
		randVal2 = static_cast<double>(rand()) / RAND_MAX;
		cout << "randVal1: " << randVal1 << ";\trandVal2: " << randVal2 << endl;
		for (int i = 0; i < pSize; i++)
		{
			cumulativeProb += chromosomesDict[i][2];
			cout << "Current cumulative: " << cumulativeProb << ";\tChecking chromosome " << i << endl;
			if (!parent1Chosen && cumulativeProb >= randVal1)
			{
				parent1 = i;
				parent1Chosen = true;
				cout << "\\***\trandVal1 falls between chromosome " << i - 1 << " and chromosome " << i << "; hence choromosome " << i << " is selected.\t***\\" << endl;
			}

			if (!parent2Chosen && cumulativeProb >= randVal2)
			{
				parent2 = i;
				parent2Chosen = true;
				cout << "\\***\trandVal2 falls between chromosome " << i - 1 << " and chromosome " << i << "; hence choromosome " << i << " is selected.\t***\\" << endl;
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
			cout << "Parents are the same, reselecting..." << endl;
			cout << endl;
		}
	} while (parent1 == parent2);
	cout << endl;

	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[parent1][i];
		parentsAndOffsprings[1][i] = chromosome[parent2][i];
	}
	selectedParentsIndicesInPop[0] = parent1;
	selectedParentsIndicesInPop[1] = parent2;
	cout << "Parent 1: Chomosome " << selectedParentsIndicesInPop[0] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[0]] << endl;
	cout << "Parent 2: Chomosome " << selectedParentsIndicesInPop[1] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[1]] << endl;
}

void splitRankedSelection()
{
	cout << "Split rank selection is used" << endl;
	// Step 0: Initialize a dictionary-like structure to store indices and fitness values of chromosomes
	cout << "Step 0: Initialize a dictionary-like structure to store indices and fitness values of chromosomes" << endl;
	double chromosomesDict[pSize][3];
	for (int i = 0; i < pSize; i++)
	{
		chromosomesDict[i][0] = i;		  // Col 1 == Index of chromosome
		chromosomesDict[i][1] = fit[i]; // Col 2 == Fitness value of chromosome
		chromosomesDict[i][2] = 0;		  // Col 3 == Probability of the chromosome being selected
		cout << "Chromosome " << chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
	}
	cout << endl;

	// Step 1: Sort the chromosomes based on the descending order of fitness value
	cout << "Step 1: Sort the chromosomes based on the descending order of fitness value" << endl;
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
	for (int i = 0; i < pSize; i++)
	{
		cout << "Chromosome " << (int)chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
	}
	cout << endl;

	// Step 2: Assign the probability of a chromosome being selected
	// 	For the first half of the chromosomes, the probability of being selected p(i) is
	//			(λ−)(8i / (k (k + 2)))
	// 	For the second half of the chromosomes, the probability of being selected p(i) is
	//			(λ+)(8i / (k (3k + 2)))
	// 	Where λ− + λ+ = 1,  λ− ≥ 0, and k == population size
	cout << "Step 2: Assign the probability of a chromosome being selected\n"
			  "For the first half of the chromosomes, the probability of being selected p(i) is\n"
			  "	(lambda-)(8i / (k (k + 2)))\n"
			  "For the second half of the chromosomes, the probability of being selected p(i) is\n"
			  "	(lambda+)(8i / (k (3k + 2)))\n"
			  "Where lambda- + lambda+ = 1, lambda- >= 0, and k == population size"
		  << endl;
	int threshold = pSize / 2;
	double par1 = 0.3, par2 = 1 - par1; // par1 == λ−; par2 == λ+
	for (int i = 0; i < pSize; i++)
	{
		if (i < threshold)
		{
			chromosomesDict[i][2] = par1 * (8.0 * (i + 1) / (pSize * (pSize + 2)));
			cout << "1st half;\tChromosome " << (int)chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
		}
		else
		{
			chromosomesDict[i][2] = par2 * (8.0 * (i + 1) / (pSize * (3 * pSize + 2)));
			cout << "2nd half;\tChromosome " << (int)chromosomesDict[i][0] << ";\tFitness value: " << chromosomesDict[i][1] << ";\tProbability of being selected: " << chromosomesDict[i][2] << endl;
		}
	}
	cout << endl;

	// Step 3: Apply roulette-wheel selection as the sampling scheme for mating process
	cout << "Step 3: Apply roulette-wheel selection as the sampling scheme for mating process" << endl;
	double cumulativeProb;
	double randVal1 = static_cast<double>(rand()) / RAND_MAX, randVal2 = 0;
	int parent1, parent2;
	bool parent1Chosen = false, parent2Chosen = false;
	do
	{
		cumulativeProb = 0;
		randVal2 = static_cast<double>(rand()) / RAND_MAX;
		cout << "randVal1: " << randVal1 << ";\trandVal2: " << randVal2 << endl;
		for (int i = 0; i < pSize; i++)
		{
			cumulativeProb += chromosomesDict[i][2];
			cout << "Current cumulative: " << cumulativeProb << ";\tChecking chromosome " << i << endl;
			if (!parent1Chosen && cumulativeProb >= randVal1)
			{
				parent1 = i;
				parent1Chosen = true;
				cout << "\\***\trandVal1 falls between chromosome " << i - 1 << " and chromosome " << i << "; hence choromosome " << i << " is selected.\t***\\" << endl;
			}

			if (!parent2Chosen && cumulativeProb >= randVal2)
			{
				parent2 = i;
				parent2Chosen = true;
				cout << "\\***\trandVal2 falls between chromosome " << i - 1 << " and chromosome " << i << "; hence choromosome " << i << " is selected.\t***\\" << endl;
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
			cout << "Parents are the same, reselecting..." << endl;
			cout << endl;
		}
	} while (parent1 == parent2);
	cout << endl;

	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[parent1][i];
		parentsAndOffsprings[1][i] = chromosome[parent2][i];
	}
	selectedParentsIndicesInPop[0] = parent1;
	selectedParentsIndicesInPop[1] = parent2;
	cout << "Parent 1: Chomosome " << selectedParentsIndicesInPop[0] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[0]] << endl;
	cout << "Parent 2: Chomosome " << selectedParentsIndicesInPop[1] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[1]] << endl;
}

void proposedSelection()
{
	cout << "Proposed selection is used" << endl;
	// Step 1: Determine the tournament size
	cout << "Step 1: Determine the tournament size" << endl;
	if (curGeneration % ITSIncrementInterval == 0)
	{
		tournamentSizeForITS += ITSIncrementSize; // The minimum tournament size would be 4
		cout << "Tournament size: " << tournamentSizeForITS << endl;
	}
	cout << endl;

	// Step 2: Select the contestants for tournament
	cout << "Step 2: Select the contestants for tournament" << endl;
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
		cout << "Contestant " << (i + 1) << ": Chromosome " << (int)contestants[i][0] << ";\tFitness value: " << contestants[i][1] << endl;
	}
	cout << endl;

	// Step 3: Sort the contestants in ascending order
	cout << "Step 3: Sort the contestants in ascending order" << endl;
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
	for (int i = 0; i < tournamentSizeForITS; i++)
	{
		cout << "Contestant " << (i + 1) << ": Chromosome " << (int)contestants[i][0] << ";\tFitness value: " << contestants[i][1] << endl;
	}
	cout << endl;

	// Step 4: Select the first two elements in the sorted array
	cout << "Step 4: Select the first two elements in the sorted array" << endl;
	selectedParentsIndicesInPop[0] = contestants[0][0];
	selectedParentsIndicesInPop[1] = contestants[1][0];
	cout << "Parent 1: Chomosome " << selectedParentsIndicesInPop[0] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[0]] << endl;
	cout << "Parent 2: Chomosome " << selectedParentsIndicesInPop[1] << ";\t\tFitness value: " << fit[selectedParentsIndicesInPop[1]] << endl;
	for (int i = 0; i < dimension; i++)
	{
		parentsAndOffsprings[0][i] = chromosome[selectedParentsIndicesInPop[0]][i];
		parentsAndOffsprings[1][i] = chromosome[selectedParentsIndicesInPop[1]][i];
	}
	cout << endl;
}

//------------------------------------------------------------------------------------------------------------------------------
// Crossover Operations
void twoPointCrossover()
{
	cout << "Two point crossover is used" << endl;
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	cout << "Step 1: Determine whether to perform crossover" << endl;
	cout << "genCrossProb: " << genCrossProb << endl;
	cout << "DCP: " << DCP << endl;
	if (genCrossProb <= DCP)
	{
		cout << "genCrossProb <= DCP; hence, crossover is performed" << endl;
		cout << endl;

		cout << "Step 2: Determine the two crossover points" << endl;
		int half = dimension / 2;
		int firstPoint = getrandom(1, half - 1);
		int secPoint = getrandom(half, dimension - 2);
		cout << "1st point: " << firstPoint << endl;
		cout << "2nd point: " << secPoint << endl;
		cout << endl;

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
		cout << "genCrossProb > DCP; hence, crossover is not performed" << endl;
		for (int iter = 0; iter < dimension; iter++)
		{
			parentsAndOffsprings[2][iter] = parentsAndOffsprings[0][iter];
			parentsAndOffsprings[3][iter] = parentsAndOffsprings[1][iter];
		}
		cout << endl;
	}
	cout << "After crossover: " << endl;
	showParentAndOffspringGenes();
}

void shuffleCrossover()
{
	cout << "Shuffle crossover is used" << endl;
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	cout << "Step 1: Determine whether to perform crossover" << endl;
	cout << "genCrossProb: " << genCrossProb << endl;
	cout << "DCP: " << DCP << endl;
	if (genCrossProb <= DCP)
	{
		cout << "genCrossProb <= DCP; hence, crossover is performed" << endl;
		cout << endl;

		cout << "Step 2: Initialize an indices array for shuffling purpose" << endl;
		int indicesArr[dimension] = {0};
		for (int i = 0; i < dimension; i++)
		{
			indicesArr[i] = i;
			cout << i << " ";
		}
		cout << endl
			  << endl;

		// Perform shuffling on the indices array
		cout << "Step 3: Perform shuffling on the indices array" << endl;
		for (int i = 0; i < dimension; i++)
		{
			int randVal = rand() % dimension;
			if (i != randVal)
			{
				swapFunc(indicesArr[i], indicesArr[randVal]);
			}
		}
		for (int i = 0; i < dimension; i++)
		{
			cout << indicesArr[i] << " ";
		}
		cout << endl
			  << endl;

		// Perform single-point crossover on the childs
		cout << "Step 4: Perform single-point crossover on the shuffled parents" << endl;
		int crossoverPoint = getrandom(1, dimension - 2);
		cout << "Crossover point: " << crossoverPoint << endl;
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
		showParentAndOffspringGenes();
		cout << endl;

		// Unshuffle the child arrays
		cout << "Step 5: Unshuffle the child arrays" << endl;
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
		cout << "genCrossProb > DCP; hence, crossover is not performed" << endl;
		for (int j = 0; j < dimension; j++)
		{
			parentsAndOffsprings[2][j] = parentsAndOffsprings[0][j];
			parentsAndOffsprings[3][j] = parentsAndOffsprings[1][j];
		}
	}
	showParentAndOffspringGenes();
	cout << endl;
}

void ringCrossover()
{
	cout << "Ring crossover is used" << endl;
	cout << "Step 1: Determine whether to perform crossover" << endl;
	double genCrossProb = static_cast<double>(rand()) / RAND_MAX;
	cout << "genCrossProb: " << genCrossProb << endl;
	cout << "DCP: " << DCP << endl;

	if (genCrossProb <= DCP)
	{
		cout << "genCrossProb <= DCP; hence, crossover is performed" << endl;
		cout << endl;

		// Step 1: Form the ring
		cout << "Step 2: Form the ring" << endl;
		double ring[dimension * 2];
		for (int i = 0; i < dimension; i++)
		{
			ring[i] = parentsAndOffsprings[0][i];
			ring[i + dimension] = parentsAndOffsprings[1][i];
		}
		for (int i = 0; i < 2 * dimension; i++)
		{
			cout << ring[i] << " ";
		}
		cout << endl
			  << endl;

		// Step 2: Cut the ring
		int cutPoint = getrandom(1, dimension - 2); // Ensure that generated offsprings wont be the same as parents
		cout << "Step 3: Cut the ring" << endl;
		cout << "Cut point: " << cutPoint << endl;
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
		cout << "genCrossProb > DCP; hence, crossover is not performed" << endl;
		for (int j = 0; j < dimension; j++)
		{
			parentsAndOffsprings[2][j] = parentsAndOffsprings[0][j];
			parentsAndOffsprings[3][j] = parentsAndOffsprings[1][j];
		}
	}
	showParentAndOffspringGenes();
	cout << endl;
}

void proposedCrossover()
{
	cout << "\n\tProposed Crossover is used" << endl;
	cout << "Step 1: Determine whether to perform crossover" << endl;
	double genCrossProb = 0; // static_cast<double>(rand()) / RAND_MAX;
	cout << "genCrossProb: " << genCrossProb << endl;
	cout << "DCP: " << DCP << endl;
	double probArr[dimension];
	if (genCrossProb <= DCP)
	{
		cout << "\nGenerated Probability ≤ dcp, Crossover is performed. \n\n";
		const int n = 6;
		int nPtArr[n - 1];
		for (int i = 0; i < n; i++)
		{
			nPtArr[i] = (i + 1) * dimension / n;
		}
		cout << "\nStep 2 : N-point Crossover\n\t5 equal points in dimension : " << dimension << "div 5, points : ";
		for (int i : nPtArr)
		{
			cout << i << ' ';
		}
		cout << endl
			  << endl;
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

		for (int i = 0; i < 4; i++)
		{
			cout << "Paroff " << i % 2 + 1 << " :\t";
			for (int j = 0; j < dimension; j++)
			{
				if (j == 1 || j == 2 || j == 4 || j == 5 || j == 6)
					cout << "\t|" << right << parentsAndOffsprings[i][j];
				else
					cout << "\t" << right << parentsAndOffsprings[i][j];
			}
			cout << endl;
		}

		for (int i = 0; i < dimension; i++)
		{
			double randVal = static_cast<double>(rand()) / RAND_MAX;
			probArr[i] = randVal;
		}
		cout << "\nStep 3 : Uniform Crossover\n";

		cout << endl
			  << "\tif random > 0.7, swap element\n\t\tBefore\n";
		for (int i = 0; i < 2; i++)
		{
			cout << "Paroff " << i + 3 << " :\t";
			for (int j = 0; j < dimension; j++)
			{
				cout << "\t" << right << parentsAndOffsprings[i][j];
			}
			cout << endl;
		}
		for (int i = 0; i < dimension; i++)
		{
			if (probArr[i] >= 0.7)
			{
				swapFunc(parentsAndOffsprings[2][i], parentsAndOffsprings[3][i]);
			}
		}
		cout << "Array\t:\t\t";
		for (double i : probArr)
		{
			cout << i << "\t";
		}
		cout << "\n\t\tAfter\n";
		for (int i = 0; i < 2; i++)
		{
			cout << "Paroff " << i + 3 << " :\t";
			for (int j = 0; j < dimension; j++)
			{
				cout << "\t" << right << parentsAndOffsprings[i][j];
			}
			cout << endl;
		}
		cout << "\t\t\nDone Crossover\n";
	}
	else
	{
		cout << "\nGenerated Probability > dcp, Crossover is NOT performed. \n\n\tMove to mutation\n";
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
	cout << "Uniform mutation is used" << endl;
	cout << "DMP: " << DMP << endl;
	double value1 = 0, value2 = 0, gmp = 0;
	for (int i = 0; i < dimension; i++)
	{
		gmp = static_cast<double>(rand()) / RAND_MAX;
		if (gmp <= DMP)
		{
			cout << "Mutation is performed on gene " << i << ";\tCurrent genMutProb: " << gmp << endl;
			value1 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			while (value1 == value2)
			{
				value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			}
			parentsAndOffsprings[2][i] = value1;
			parentsAndOffsprings[3][i] = value2;
		}
		else
		{
			cout << "Mutation is not performed on gene " << i << ";\tCurrent genMutProb: " << gmp << endl;
		}
	}
	cout << endl;
	showParentAndOffspringGenes();
	cout << endl;
}

void randomMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	cout << "Random mutation is used" << endl;
	cout << "DMP: " << DMP << endl;
	double gmp = 0;
	const int MAX_MUTATION = 5;
	int mutationIndices[MAX_MUTATION];
	// Generate an array with unique positions to be mutate
	cout << "Step 1: Determine potential positons for mutation" << endl;
	cout << "Potential positons: ";
	for (int i = 0; i < MAX_MUTATION; i++)
	{
		int mutationIndex = rand() % dimension;
		for (; !isUnique(mutationIndices, i + 1, mutationIndex);)
		{
			mutationIndex = rand() % dimension;
		}
		mutationIndices[i] = mutationIndex;
		cout << mutationIndex << " ";
	}
	cout << endl
		  << endl;

	// Determine whether to mutate
	cout << "Step 2: Determine whether to mutate " << endl;
	for (int i = 0; i < MAX_MUTATION; i++)
	{
		gmp = static_cast<double>(rand()) / RAND_MAX;
		if (gmp <= DMP)
		{
			cout << "Mutation is performed on gene " << mutationIndices[i] << ";\tCurrent genMutProb: " << gmp << endl;
			int indexToMutate = rand() % dimension;
			parentsAndOffsprings[2][mutationIndices[i]] = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			parentsAndOffsprings[3][mutationIndices[i]] = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
		}
		else
		{
			cout << "Mutation is not performed on gene " << mutationIndices[i] << ";\tCurrent genMutProb: " << gmp << endl;
		}
	}
	showParentAndOffspringGenes();
	cout << endl;
}

void invertedDisplacementMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	cout << "Inverted displacement is used" << endl;
	// Step 1: Perform inverted mutation
	cout << "Step 1: Perform inverted mutation " << endl;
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
	cout << "Start index for inversion\t: " << startIndex << endl;
	cout << "End index for inversion\t: " << endIndex << endl;
	cout << "Note that start and end indices are not considered during swapping" << endl;
	for (int i = 2; i < 4; i++)
	{
		temp1 = startIndex;
		temp2 = endIndex;
		while (++temp1 < --temp2)
		{
			swapFunc(parentsAndOffsprings[i][temp1], parentsAndOffsprings[i][temp2]); // Start and end indices are not included in the swapping process
		}
	}
	showParentAndOffspringGenes();
	cout << endl;

	// Step 2: Perform displacement
	cout << "Step 2: Perform displacement " << endl;
	if (startIndex != 0 || endIndex != dimension - 1) // Do not perform displacement when there is no space for displacement
	{
		int displacementPosition;
		do
		{
			displacementPosition = rand() % dimension;
		} while (displacementPosition >= startIndex && displacementPosition <= endIndex);
		cout << "Displacement position: " << displacementPosition << endl;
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
	else
	{
		cout << "No displacement is performed" << endl;
	}
	showParentAndOffspringGenes();
	cout << endl;
}

void proposedMutation(double rangeMin, double rangeMax, double rangeDiv)
{
	cout << "Proposed mutation is used" << endl;
	double value1 = 0, value2 = 0, gmp = 0;
	cout << "Step 1: Perform uniform mutation" << endl;
	for (int i = 0; i < dimension; i++)
	{
		gmp = static_cast<double>(rand()) / RAND_MAX;
		if (gmp <= DMP)
		{
			cout << "Mutation is performed on gene " << i << ";\tCurrent genMutProb: " << gmp << endl;
			value1 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			while (value1 == value2)
			{
				value2 = static_cast<double>(getrandom(-rangeMin, rangeMax)) / rangeDiv;
			}
			parentsAndOffsprings[2][i] = value1;
			parentsAndOffsprings[3][i] = value2;
		}
		else
		{
			cout << "Mutation is not performed on gene " << i << ";\tCurrent genMutProb: " << gmp << endl;
		}
	}
	showParentAndOffspringGenes();
	cout << endl;

	// Interchange operation
	cout << "Step 2: Perform interchange mutation" << endl;
	int inter1 = rand() % dimension;
	int inter2 = rand() % dimension;
	cout << "Interchange point 1: " << inter1 << endl;
	cout << "Interchange point 2: " << inter2 << endl;
	while (inter1 == inter2)
	{
		inter2 = rand() % dimension;
	}
	swapFunc(parentsAndOffsprings[2][inter1], parentsAndOffsprings[2][inter2]);
	swapFunc(parentsAndOffsprings[3][inter1], parentsAndOffsprings[3][inter2]);
	showParentAndOffspringGenes();
	cout << endl;
}

//------------------------------------------------------------------------------------------------------------------------
// Replacement Operations

void weakParentReplacement()
{
	cout << "Weak parent replacement is used" << endl;
	double firstLowestChromoFitness = pow(999, 30);
	double secondLowestChromoFitness = pow(999, 30);
	int firstLowestIndex = -1;
	int secondLowestIndex = -1;
	showParentsAndOffsprings();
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
	switch (firstLowestIndex)
	{
	case 0:
		cout << "Parent 1 is selected" << endl;
		break;
	case 1:
		cout << "Parent 2 is selected" << endl;
		break;
	case 2:
		cout << "Child 1 is selected" << endl;
		break;
	case 3:
		cout << "Child 2 is selected" << endl;
		break;
	}
	switch (secondLowestIndex)
	{
	case 0:
		cout << "Parent 1 is selected" << endl;
		break;
	case 1:
		cout << "Parent 2 is selected" << endl;
		break;
	case 2:
		cout << "Child 1 is selected" << endl;
		break;
	case 3:
		cout << "Child 2 is selected" << endl;
		break;
	}

	for (int i = 0; i < dimension; i++)
	{
		chromosome[selectedParentsIndicesInPop[0]][i] = parentsAndOffsprings[firstLowestIndex][i];
		chromosome[selectedParentsIndicesInPop[1]][i] = parentsAndOffsprings[secondLowestIndex][i];
	}

	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[firstLowestIndex];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[secondLowestIndex];
	cout << endl;
}

void tournamentReplacement()
{
	cout << "Tournament replacement is used" << endl;
	showParentsAndOffsprings();
	int contestant1 = 0, contestant2 = 0;
	int newChromo1 = 0, newChromo2 = 0;

	contestant1 = rand() % 4;
	do
	{
		contestant2 = rand() % 4;
	} while (contestant1 == contestant2);
	newChromo1 = parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant2] ? contestant1 : contestant2;
	cout << "Current contestants for tournament1 are parent and offspring no " << contestant1 << " and " << contestant2 << endl;
	do
	{
		contestant1 = rand() % 4;
		do
		{
			contestant2 = rand() % 4;
		} while (contestant1 == contestant2);
		cout << "Current contestants for tournament2 are parent and offspring no " << contestant1 << " and " << contestant2 << endl;
		newChromo2 = parentsAndOffspringsFitness[contestant1] < parentsAndOffspringsFitness[contestant2] ? contestant1 : contestant2;
	} while (newChromo1 == newChromo2);
	switch (newChromo1)
	{
	case 0:
		cout << "Parent 1 is selected" << endl;
		break;
	case 1:
		cout << "Parent 2 is selected" << endl;
		break;
	case 2:
		cout << "Child 1 is selected" << endl;
		break;
	case 3:
		cout << "Child 2 is selected" << endl;
		break;
	}
	switch (newChromo2)
	{
	case 0:
		cout << "Parent 1 is selected" << endl;
		break;
	case 1:
		cout << "Parent 2 is selected" << endl;
		break;
	case 2:
		cout << "Child 1 is selected" << endl;
		break;
	case 3:
		cout << "Child 2 is selected" << endl;
		break;
	}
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
	cout << "Triple tournament replacement is used" << endl;
	showParentsAndOffsprings();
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
	cout << "Current contestants for tournament1 are parent and offspring no " << contestant1 << ", " << contestant2 << " and " << contestant3 << endl;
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
		cout << "Current contestants for tournament2 are parent and offspring no " << contestant1 << ", " << contestant2 << " and " << contestant3 << endl;
	} while (newChromo1 == newChromo2);
	cout << "Parent and offspring no " << newChromo1 << " and " << newChromo2 << " are selected" << endl;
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
	cout << "Proposed replacement is used" << endl;
	int newParent1 = 0, newParent2 = 0;
	int parent1 = 0, parent2 = 1;
	int child1 = 2, child2 = 3;
	showParentsAndOffsprings();

	newParent1 = parentsAndOffspringsFitness[parent1] < parentsAndOffspringsFitness[parent2] ? parent1 : parent2;
	newParent2 = parentsAndOffspringsFitness[child1] < parentsAndOffspringsFitness[child2] ? child1 : child2;

	switch (newParent1)
	{
	case 0:
		cout << "Parent 1 is selected" << endl;
		break;
	case 1:
		cout << "Parent 2 is selected" << endl;
		break;
	case 2:
		cout << "Child 1 is selected" << endl;
		break;
	case 3:
		cout << "Child 2 is selected" << endl;
		break;
	}

	switch (newParent2)
	{
	case 0:
		cout << "Parent 1 is selected" << endl;
		break;
	case 1:
		cout << "Parent 2 is selected" << endl;
		break;
	case 2:
		cout << "Child 1 is selected" << endl;
		break;
	case 3:
		cout << "Child 2 is selected" << endl;
		break;
	}
	for (int i = 0; i < dimension; i++)
	{
		chromosome[selectedParentsIndicesInPop[0]][i] = parentsAndOffsprings[newParent1][i];
		chromosome[selectedParentsIndicesInPop[1]][i] = parentsAndOffsprings[newParent2][i];
	}
	fit[selectedParentsIndicesInPop[0]] = parentsAndOffspringsFitness[newParent1];
	fit[selectedParentsIndicesInPop[1]] = parentsAndOffspringsFitness[newParent2];
	cout << endl;
}

//------------------------------------------------------------------------------------------------------------------------

void generatePopulation(double rangeMin, double rangeMax, double rangeDiv)
{
	double r = 0;
	// cout << "Generate population" << endl;
	for (int i = 0; i < pSize; i++)
	{
		// Generate population with n = pSize
		for (int j = 0; j < dimension; j++)
		{
			// Initialize the dimension values of each chromosome
			r = getrandom(-rangeMin, rangeMax);
			r /= rangeDiv;
			chromosome[i][j] = r;
			// cout << "x ";
		}
		// cout << endl;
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

//------------------------------------------------------------------------------------------------------------------------------
void showChromo()
{
	for (int i = 0; i < pSize; i++)
	{
		cout << "Chromosome " << i << endl;
		cout << "[";
		for (int j = 0; j < dimension; j++)
		{
			cout << fixed << setw(10) << setprecision(6) << chromosome[i][j];
			if (j == dimension - 1)
			{
				cout << "]";
			}
			else
			{
				cout << ", ";
			}
		}
		cout << "\n"
			  << endl;
	}
}

void showChromoFtiness()
{
	for (int i = 0; i < pSize; i++)
	{
		cout << "Chromosome " << i << ";\tFitness value: " << fit[i] << "\n"
			  << endl;
	}
}

void showParentsAndOffsprings()
{
	for (int i = 0; i < 4; i++)
	{
		if (i < 2)
		{
			cout << "Parent " << (i + 1) << ";\tFitness value: " << parentsAndOffspringsFitness[i] << endl;
		}
		else
		{
			cout << "Child " << (i - 1) << ";\tFitness value: " << parentsAndOffspringsFitness[i] << endl;
		}
	}
}

void showParentAndOffspringGenes()
{
	for (int i = 0; i < 4; i++)
	{
		if (i < 2)
		{
			cout << "Parent " << (i + 1) << endl;
			cout << "[";
			for (int j = 0; j < dimension; j++)
			{
				cout << fixed << setw(10) << setprecision(6) << parentsAndOffsprings[i][j];
				if (j == dimension - 1)
				{
					cout << " ]";
				}
				else
				{
					cout << ", ";
				}
			}
			cout << endl;
		}
		else
		{
			cout << "Child " << (i - 1) << endl;
			cout << "[";
			for (int j = 0; j < dimension; j++)
			{
				cout << fixed << setw(10) << setprecision(6) << parentsAndOffsprings[i][j];
				if (j == dimension - 1)
				{
					cout << " ]";
				}
				else
				{
					cout << ", ";
				}
			}
			cout << endl;
		}
	}
}
