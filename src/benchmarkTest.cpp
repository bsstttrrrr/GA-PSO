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
// #define getrandom(min, max) (static_cast<long long>(rand()) * (max - min + 1) / RAND_MAX) + min
#define getrandom(min, max) (static_cast<long long>(rand()) * (max - min) / RAND_MAX) + min
#define dimension 30 // number of bits (dimension size)
using namespace std;

double chromosome[dimension]; // chromosome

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

void initializeChromo(double rangeMin, double rangeMax, double rangeDiv);
void showChromo();

int main()
{
   // srand(time(0));
   int m = 0;
   // cout << "Dimension values: " << endl;
   initializeChromo(inputDomains[m][0], inputDomains[m][1], inputDomains[m][2]);
   showChromo();
   // cout << endl;
   cout << "Result: " << funcs[m](chromosome) << endl;
   return 0;
}

void showChromo()
{
   cout << "[";
   for (int i = 0; i < dimension; i++)
   {
      if (i == dimension - 1)
      {
         cout << chromosome[i] << "]";
      }
      else
      {
         cout << chromosome[i] << ",";
      }
   }
   // cout << "Max: " << *max_element(chromosome , chromosome + dimension) << endl;
   // cout << "Min: " << *min_element(chromosome , chromosome + dimension) << endl;
   cout << endl;
}

void initializeChromo(double rangeMin, double rangeMax, double rangeDiv)
{

   double r = 0;
   // Generate population with n = pSize
   for (int j = 0; j < dimension; j++)
   {
      // Initialize the dimension values of each chromosome
      r = getrandom(-rangeMin, rangeMax);
      r /= rangeDiv;
      chromosome[j] = r;
   }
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