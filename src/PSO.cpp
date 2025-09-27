/*
Authors: 
    [1] Bester Loo Man Ting
    [2] Kam Chee Qin
*/
#include <iostream>
#include <fstream>
#include <cstdlib>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <cmath>
#include <cstring>
#include <iomanip>
#define getrandom(min, max) (static_cast<long long>(rand()) * (max - min + 1) / RAND_MAX) + min
#define gen 2000
#define sSize 40
#define dimension 30
using namespace std;

const double W = 0.7; // Inertia weight
const double C1 = 2;  // Cognitive learning factor
const double C2 = 2;  // Social learning factor
const int BENCHMARK_FUNC_NO = 10;
const int EXPERIMENT_TO_RUN = 10;
double particle[sSize][dimension];
double particleFit[sSize];
double particlePBest[sSize][dimension];
double particlePBestFit[sSize];
double particleGBest[dimension];
double particleGBestFit;
double particleVelocity[sSize][dimension];
string outFile = "";
ofstream outfileO;

void generatePopulation(double rangeMin, double rangeMax, double rangeDiv);
void updateSwarmFitness(double (*fitnessFunc)(double[]));
void updatePBest();
void updateGBest();
void updateParticleVelocity();
void updateParticlePosition(double rangeMax);
void outputLFVAfterPSO(ofstream &outFile);
void getSwarmDetails();
void presentation_function(int cur_gen);
void determine_PBest_GBest();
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

typedef double (*FitnessFunc)(double[]);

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

double inputDomains[][3] = {
    {5120, 5120, 1000},     // 1. Sphere function
    {32768, 32768, 1000},   // 2. Ackley function
    {5120, 5120, 1000},     // 3. Rastrigin function
    {5000, 10000, 1000},    // 4. Zakharov function
    {5120, 5120, 1000},     // 5. Axis Parallel Hyper-Ellipsoid function
    {600000, 600000, 1000}, // 6. Griewank function
    {1000, 1000, 1000},     // 7. Sum of Different Powers function
    {65536, 65536, 1000},   // 8. Rotated Hyper-Ellipsoid function
    {5000, 5000, 1000},     // 9. Schwefel 2.22 function
    {1000, 1000, 1000},     // 10. Exponential function
};

int main()
{
    int currentFunc = 0, currentExp = 0;
    char currentFuncInChar[10];
    char currentExpInChar[10];

    srand(time(0));

    // For each benchmark function
    for (int m = 0; m < BENCHMARK_FUNC_NO; m++)
    {

        currentFunc += 1;
        currentExp = 0;
        cout << "Executing benchmark function " << currentFunc << "..." << endl;
        // For each experiment
        for (int n = 0; n < EXPERIMENT_TO_RUN; n++)
        {

            currentExp += 1;

            // Specify export location
            sprintf(currentFuncInChar, "%d", currentFunc);
            sprintf(currentExpInChar, "%d", currentExp);
            outFile = "..\\PSOresults\\PSOBenchmarkFunc" + string(currentFuncInChar) + "Exp" + string(currentExpInChar) + ".txt";
            outfileO.open(outFile.c_str(), ios::trunc);

            // CPU Time
            clock_t start, end;
            start = clock();

           // Swarm Initialization
            generatePopulation(inputDomains[m][0], inputDomains[m][1], inputDomains[m][2]);
            updateSwarmFitness(funcs[m]);
            determine_PBest_GBest();
           
            for (int i = 0; i < gen; i++)
            {
                // Updating particle velocity and position according to the velocity and position updating equation
                updateParticleVelocity();
                updateParticlePosition(inputDomains[m][1]);
                // Particle Fitness Evaluation
                updateSwarmFitness(funcs[m]);

                // Update pBest and gBest
                updatePBest();
                updateGBest();
                
                // presentation_function(i);
                // Output the lowest fitness value of current generation to txt file
                outfileO << setprecision(6) << particleGBestFit << endl;
            }

            // Output the particle with lowest fitness value of population after PSO terminates
            outputLFVAfterPSO(outfileO);

            // Display the execution time for this experiment in txt file
            end = clock();
            outfileO << (double)(end - start) / CLOCKS_PER_SEC << "\n\n";
            outfileO.close();
        }
    }

    cout << "Execution Finished ... " << endl;
    return 0;
}

//------------------------------------------------------------------------------------------------------------------------------ //
void generatePopulation(double rangeMin, double rangeMax, double rangeDiv)
{
    // Initialize particles in swarm
    for (int i = 0; i < sSize; i++)
    {
        for (int j = 0; j < dimension; j++)
        {
            // Generate random value for each dimension of particle
            double r = getrandom(-rangeMin, rangeMax);
            r /= rangeDiv;
            particle[i][j] = r;
            // Initialize the pBest of particle
            particlePBest[i][j] = pow(999,30);
            // Initialize the velocity of particle
            particleVelocity[i][j] = 0;
            particleGBestFit = pow(999,30);
            particleGBest[j] = 0;//init G_Best
        }
    }
}
//------------------------------------------------------------------------------------------------------------------------------ //
void determine_PBest_GBest(){
    for(int i = 0; i < sSize; i++)
    {
        if(particleFit[i] < particlePBestFit[i])
        {
            particlePBestFit[i] = particleFit[i];
            for(int j = 0; j < dimension; j++)
            {
                particlePBest[i][j] = particle[i][j];
            }
        }
    }
    for(int k = 0; k < sSize; k++)
    {
        if(particlePBestFit[k] < particleGBestFit)
        {
            particleGBestFit = particlePBestFit[k];
            for(int l = 0; l < dimension; l++)
            {
                particleGBest[l] = particlePBest[k][l];
            }
        }
    }
}
//------------------------------------------------------------------------------------------------------------------------------ //
void updateSwarmFitness(double (*fitnessFunc)(double[]))
{
    for (int i = 0; i < sSize; i++)
    {
        particleFit[i] = fitnessFunc(particle[i]);
        particlePBestFit[i] = fitnessFunc(particlePBest[i]);
    }
}

//------------------------------------------------------------------------------------------------------------------------------ //
void updatePBest()
{
    double currrentParticleFit, currentParticlePBestFit;
    for (int i = 0; i < sSize; i++)
    {
        currrentParticleFit = particleFit[i];
        currentParticlePBestFit = particlePBestFit[i];
        if (currrentParticleFit < currentParticlePBestFit)
        {
            for (int j = 0; j < dimension; j++)
            {
                particlePBest[i][j] = particle[i][j];
            }
            particlePBestFit[i] = currrentParticleFit;
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------ //
void updateGBest()
{
    double currentParticleFitness;
    for (int i = 0; i < sSize; i++)
    {
        currentParticleFitness = particleFit[i];
        if (currentParticleFitness < particleGBestFit)
        {
            particleGBestFit = currentParticleFitness;
            for (int j = 0; j < dimension; j++)
            {
                particleGBest[j] = particle[i][j];
            }
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------ //
void updateParticleVelocity()
{
    for (int i = 0; i < sSize; i++)
    {
        for (int j = 0; j < dimension; j++)
        {
            double rand1 = getrandom(0, 1000000);
            double rand2 = getrandom(0, 1000000);
            double curPosPBestDistance = particlePBest[i][j] - particle[i][j];
            double curPosGBestDistance = particleGBest[j] - particle[i][j];
            rand1 /= 1000000;
            rand2 /= 1000000;
            particleVelocity[i][j] = (W * particleVelocity[i][j]) + (C1 * rand1 * curPosPBestDistance) + (C2 * rand2 * curPosGBestDistance);
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------ //
void updateParticlePosition(double rangeMax)
{
    double X_max = rangeMax/1000;
    for (int i = 0; i < sSize; i++)
    {
        for (int j = 0; j < dimension; j++)
        {
            if((particle[i][j] + particleVelocity[i][j]) > X_max)
            {
                particle[i][j] = X_max;
            } else if((particle[i][j] + particleVelocity[i][j]) < -X_max)
            {
                
                particle[i][j] = -X_max;
            }
            else
            {
                particle[i][j] += particleVelocity[i][j];
            }
        }
    }
}

//------------------------------------------------------------------------------------------------------------------------------ //
void outputLFVAfterPSO(ofstream &outFile)
{
    outFile << endl
            << endl;
    for (int j = 0; j < dimension; j++)
    {
        outFile << setprecision(6) << particleGBest[j] << "\n";
    }
    outFile << endl;
}

//------------------------------------------------------------------------------------------------------------------------------ //
void getSwarmDetails()
{
    // This function is solely for testing purpose

    for (int i = 0; i < sSize; i++)
    {
        // Shos current particle
        cout << "Particle: " << (i + 1) << endl;
        cout << "Fitness: " << particleFit[i] << endl;

        // Show details of dimension values
        cout << "Dimension values: ";
        for (int j = 0; j < dimension; j++)
        {
            cout << particle[i][j] << " ";
        }
        cout << endl;

        // Show details of pBest
        cout << "PBest fitness values: " << particlePBestFit[i] << endl;
        cout << "PBest values: ";
        for (int j = 0; j < dimension; j++)
        {
            cout << particlePBest[i][j] << " ";
        }
        cout << endl;

        // Show details of velocity
        cout << "Particle velocity values: ";
        for (int j = 0; j < dimension; j++)
        {
            cout << particleVelocity[i][j] << " ";
        }
        cout << "\n"
             << endl;
    }

    // Show details of gBest
    cout << "GBest fitness: " << particleGBestFit << endl;
    cout << "GBest values: ";
    for (int i = 0; i < dimension; i++)
    {
        cout << particleGBest[i] << " ";
    }
    cout << endl;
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
