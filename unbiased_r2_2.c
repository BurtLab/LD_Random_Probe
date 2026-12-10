#include <R.h>
#include <Rdefines.h>
#include <Rinternals.h>
#include <Rmath.h>
#include <omp.h>

//#define PI 3.14159265358979323846

// CALCULATE CORRELATION, FROM SUMS, SUMS OF SQUARES, SUM OF PRODUCT
double corr_kernel(double sum_a, double sum_a2, double sum_b, double sum_b2, double sum_ab, int loci)
{
	double dloci=(double) loci;
	// DON'T USE LOG IN THE NUMERATOR COZ IT CAN BE NEGATIVE
	double temp1=dloci*sum_ab-sum_a*sum_b;
	double temp2=sqrt(dloci*sum_a2-sum_a*sum_a);
	double temp3=sqrt(dloci*sum_b2-sum_b*sum_b);
	return temp1/(temp2*temp3);
}

// FUNCTIONS TO CALCULATE LD BETWEEN A PAIR OF LOCI
// UNPHASED BURROWS
double burrows_kernel(Rbyte *x, Rbyte *y, int s)
{
	double ds=(double) s;
	double g[9]={0, 0, 0, 0, 0, 0, 0, 0, 0};
	Rbyte temp;
	for (int i=0; i<s; i++)
	{
		temp=x[i]+3*y[i];
		g[temp]=g[temp]+1;
	}
	double pA=(2*(g[0]+g[1]+g[2])+g[3]+g[4]+g[5])/(2*ds);
	double pB=(2*(g[0]+g[3]+g[6])+g[1]+g[4]+g[7])/(2*ds);
	double hA=(g[0]+g[1]+g[2])/ds;
	double hB=(g[0]+g[3]+g[6])/ds;
	double delta_AB=(2*g[0]+g[1]+g[3]+0.5*g[4])/ds;
	delta_AB=(delta_AB-2*pA*pB)*ds/(ds-1);
	double denom=(pA-2*pA*pA+hA)*(pB-2*pB*pB+hB);
	return delta_AB*delta_AB/denom;
}

SEXP burrows(SEXP x, SEXP y)
{
	int s=LENGTH(x);
	return ScalarReal(burrows_kernel(RAW(x), RAW(y), s));
}

SEXP burrows_block(SEXP x, SEXP y, SEXP z, SEXP ncpu)
{
	// OMP STUFF
	omp_set_dynamic(0);
	omp_set_num_threads(asInteger(ncpu));
	int loci=INTEGER(GET_DIM(z))[1]; int s=LENGTH(x);
	Rbyte *d_x=RAW(x); Rbyte *d_y=RAW(y); Rbyte *d_z=RAW(z);
	double sum_a=0; double sum_a2=0; 
	double sum_b=0; double sum_b2=0;
	double sum_ab=0; int counter=0;
	double corr=0;
	# pragma omp parallel for
	for (int i=0; i<loci; i++)
	{
		double temp1=burrows_kernel(d_x, &d_z[i*s], s);
		double temp2=burrows_kernel(d_y, &d_z[i*s], s);
		// IF NO nan IN BOTH
		if (!isnan(temp1) && !isnan(temp2))
		{
			# pragma omp atomic update
			sum_a=sum_a+temp1;
			# pragma omp atomic update
			sum_a2=sum_a2+temp1*temp1;
			# pragma omp atomic update
			sum_b=sum_b+temp2;
			# pragma omp atomic update
			sum_b2=sum_b2+temp2*temp2;
			# pragma omp atomic update
			sum_ab=sum_ab+temp1*temp2;
			# pragma omp atomic update
			counter=counter+1;
		}
	}
	corr=corr_kernel(sum_a, sum_a2, sum_b, sum_b2, sum_ab, counter);
	return ScalarReal(corr);
}
// RAGSDALE AND GRAVEL (2020) UNPHASED
double RG_unphased_D2(double *g, double ds)
{
	//double denom=ds*(ds-1)*(ds-2)*(ds-3);
	double n1=g[0]; double n2=g[1]; double n3=g[2];
	double n4=g[3]; double n5=g[4]; double n6=g[5];
	double n7=g[6]; double n8=g[7]; double n9=g[8];
	double cAB=n1+0.5*n2+0.5*n4+0.25*n5;
	double cAb=0.5*n2+n3+0.25*n5+0.5*n6;
	double caB=0.5*n4+0.25*n5+n7+0.5*n8;
	double cab=0.25*n5+0.5*n6+0.5*n8+n9;
	double DD=(cAB*cab-cAb*caB)*(cAB*cab-cAb*caB);
	double num =
        /* n2*n4 terms */
          n2*n4     - n2*n2*n4
        + 4*n3*n4   - 4*n2*n3*n4   - 4*n3*n3*n4
        - n2*n4*n4  - 4*n3*n4*n4
        /* n1*n5 terms */
        + n1*n5     - n1*n1*n5
        + n3*n5     + 2*n1*n3*n5   - n3*n3*n5
        - 4*n3*n4*n5
        - n1*n5*n5  - n3*n5*n5
        /* n1*n6 terms */
        + 4*n1*n6   - 4*n1*n1*n6
        + n2*n6     - 4*n1*n2*n6   - n2*n2*n6
        + 2*n2*n4*n6
        - 4*n1*n5*n6
        - 4*n1*n6*n6 - n2*n6*n6
        /* n2*n7 terms */
        + 4*n2*n7   - 4*n2*n2*n7
        + 16*n3*n7  - 16*n2*n3*n7  - 16*n3*n3*n7
        - 4*n2*n4*n7 - 16*n3*n4*n7
        + n5*n7     + 2*n1*n5*n7   - 4*n2*n5*n7   - 18*n3*n5*n7  - n5*n5*n7
        + 4*n6*n7   + 8*n1*n6*n7   - 16*n3*n6*n7  - 4*n5*n6*n7   - 4*n6*n6*n7
        - 4*n2*n7*n7 - 16*n3*n7*n7 - n5*n7*n7     - 4*n6*n7*n7
        /* n1*n8 terms */
        + 4*n1*n8   - 4*n1*n1*n8
        + 4*n3*n8   + 8*n1*n3*n8   - 4*n3*n3*n8
        + n4*n8     - 4*n1*n4*n8   + 2*n2*n4*n8   - n4*n4*n8
        - 4*n1*n5*n8 - 4*n3*n5*n8
        + n6*n8     + 2*n2*n6*n8   - 4*n3*n6*n8   + 2*n4*n6*n8   - n6*n6*n8
        - 16*n3*n7*n8 - 4*n6*n7*n8
        - 4*n1*n8*n8 - 4*n3*n8*n8  - n4*n8*n8     - n6*n8*n8
        /* n1*n9 terms */
        + 16*n1*n9  - 16*n1*n1*n9
        + 4*n2*n9   - 16*n1*n2*n9  - 4*n2*n2*n9
        + 4*n4*n9   - 16*n1*n4*n9  + 8*n3*n4*n9   - 4*n4*n4*n9
        + n5*n9     - 18*n1*n5*n9  - 4*n2*n5*n9   + 2*n3*n5*n9   - 4*n4*n5*n9  - n5*n5*n9
        - 16*n1*n6*n9 - 4*n2*n6*n9
        + 8*n2*n7*n9  + 2*n5*n7*n9
        - 16*n1*n8*n9 - 4*n4*n8*n9
        - 16*n1*n9*n9 - 4*n2*n9*n9 - 4*n4*n9*n9   - n5*n9*n9;
    return 4*DD+num/4;
}

double RG_unphased_pi2(double *g, double ds)
{
	//double denom=ds*(ds-1)*(ds-2)*(ds-3);
	double n1=g[0]; double n2=g[1]; double n3=g[2];
	double n4=g[3]; double n5=g[4]; double n6=g[5];
	double n7=g[6]; double n8=g[7]; double n9=g[8];
	double cAB=n1+0.5*n2+0.5*n4+0.25*n5;
	double cAb=0.5*n2+n3+0.25*n5+0.5*n6;
	double caB=0.5*n4+0.25*n5+n7+0.5*n8;
	double cab=0.25*n5+0.5*n6+0.5*n8+n9;
	double DD=(cAB+cAb)*(caB+cab)*(cAB+caB)*(cAb+cab);
    double num =
        /* constant and linear in n5 */
        - 6*n5
        + 12*n1*n5  - 4*n1*n1*n5
        + 17*n2*n5  - 20*n1*n2*n5  - 11*n2*n2*n5
        + 12*n3*n5  - 28*n1*n3*n5  - 20*n2*n3*n5  - 4*n3*n3*n5
        + 17*n4*n5  - 20*n1*n4*n5  - 32*n2*n4*n5  - 40*n3*n4*n5  - 11*n4*n4*n5
        + 11*n5*n5  - 16*n1*n5*n5  - 17*n2*n5*n5  - 16*n3*n5*n5  - 17*n4*n5*n5
        - 6*n5*n5*n5
        /* n2*n4 terms */
        + 13*n2*n4  - 16*n1*n2*n4  - 11*n2*n2*n4
        + 16*n3*n4  - 28*n1*n3*n4  - 24*n2*n3*n4  - 8*n3*n3*n4
        - 11*n2*n4*n4 - 20*n3*n4*n4
        /* n1*n6 terms */
        + 16*n1*n6  - 8*n1*n1*n6
        + 13*n2*n6  - 24*n1*n2*n6  - 11*n2*n2*n6
        - 28*n1*n3*n6 - 16*n2*n3*n6
        + 24*n4*n6  - 36*n1*n4*n6  - 38*n2*n4*n6  - 36*n3*n4*n6  - 20*n4*n4*n6
        + 17*n5*n6  - 40*n1*n5*n6  - 32*n2*n5*n6  - 20*n3*n5*n6  - 42*n4*n5*n6  - 17*n5*n5*n6
        - 20*n1*n6*n6 - 11*n2*n6*n6 - 20*n4*n6*n6 - 11*n5*n6*n6
        /* n2*n7 terms */
        + 16*n2*n7  - 28*n1*n2*n7  - 20*n2*n2*n7
        + 16*n3*n7  - 48*n1*n3*n7  - 44*n2*n3*n7  - 16*n3*n3*n7
        - 24*n2*n4*n7 - 44*n3*n4*n7
        + 12*n5*n7  - 28*n1*n5*n7  - 40*n2*n5*n7  - 48*n3*n5*n7  - 20*n4*n5*n7  - 16*n5*n5*n7
        + 16*n6*n7  - 48*n1*n6*n7  - 48*n2*n6*n7  - 44*n3*n6*n7  - 36*n4*n6*n7  - 40*n5*n6*n7  - 20*n6*n6*n7
        - 8*n2*n7*n7 - 16*n3*n7*n7 - 4*n5*n7*n7   - 8*n6*n7*n7
        /* n1*n8 terms */
        + 16*n1*n8  - 8*n1*n1*n8
        + 24*n2*n8  - 36*n1*n2*n8  - 20*n2*n2*n8
        + 16*n3*n8  - 48*n1*n3*n8  - 36*n2*n3*n8  - 8*n3*n3*n8
        + 13*n4*n8  - 24*n1*n4*n8  - 38*n2*n4*n8  - 48*n3*n4*n8  - 11*n4*n4*n8
        + 17*n5*n8  - 40*n1*n5*n8  - 42*n2*n5*n8  - 40*n3*n5*n8  - 32*n4*n5*n8  - 17*n5*n5*n8
        + 13*n6*n8  - 48*n1*n6*n8  - 38*n2*n6*n8  - 24*n3*n6*n8  - 38*n4*n6*n8  - 32*n5*n6*n8  - 11*n6*n6*n8
        - 28*n1*n7*n8 - 36*n2*n7*n8 - 44*n3*n7*n8 - 16*n4*n7*n8  - 20*n5*n7*n8  - 24*n6*n7*n8
        - 20*n1*n8*n8 - 20*n2*n8*n8 - 20*n3*n8*n8 - 11*n4*n8*n8  - 11*n5*n8*n8  - 11*n6*n8*n8
        /* n1*n9 terms */
        + 16*n1*n9  - 16*n1*n1*n9
        + 16*n2*n9  - 44*n1*n2*n9  - 20*n2*n2*n9
        - 48*n1*n3*n9 - 28*n2*n3*n9
        + 16*n4*n9  - 44*n1*n4*n9  - 48*n2*n4*n9  - 48*n3*n4*n9  - 20*n4*n4*n9
        + 12*n5*n9  - 48*n1*n5*n9  - 40*n2*n5*n9  - 28*n3*n5*n9  - 40*n4*n5*n9  - 16*n5*n5*n9
        - 44*n1*n6*n9 - 24*n2*n6*n9 - 36*n4*n6*n9 - 20*n5*n6*n9
        - 48*n1*n7*n9 - 48*n2*n7*n9 - 48*n3*n7*n9 - 28*n4*n7*n9  - 28*n5*n7*n9  - 28*n6*n7*n9
        - 44*n1*n8*n9 - 36*n2*n8*n9 - 28*n3*n8*n9 - 24*n4*n8*n9  - 20*n5*n8*n9  - 16*n6*n8*n9
        - 16*n1*n9*n9 - 8*n2*n9*n9  - 8*n4*n9*n9  - 4*n5*n9*n9;
	return DD+num/16;
}

double RG_unphased_kernel(Rbyte *x, Rbyte *y, int s)
{
	double g[9]={0, 0, 0, 0, 0, 0, 0, 0, 0};
	Rbyte temp=0; double ds=(double) s;
	for (int i=0; i<s; i++)
	{
		temp=x[i]+3*y[i];
		g[temp]=g[temp]+1;
	}
	double D2=RG_unphased_D2(g, ds);
	double pi2=RG_unphased_pi2(g, ds);
	return D2/pi2;
}

SEXP RG_unphased(SEXP x, SEXP y)
{
	int s=LENGTH(x);
	return ScalarReal(RG_unphased_kernel(RAW(x), RAW(y), s));
}

SEXP RG_unphased_block(SEXP x, SEXP y, SEXP z, SEXP ncpu)
{
	// OMP STUFF
	omp_set_dynamic(0);
	omp_set_num_threads(asInteger(ncpu));
	int loci=INTEGER(GET_DIM(z))[1]; int s=LENGTH(x);
	Rbyte *d_x=RAW(x); Rbyte *d_y=RAW(y); Rbyte *d_z=RAW(z);
	double sum_a=0; double sum_a2=0; 
	double sum_b=0; double sum_b2=0;
	double sum_ab=0; int counter=0; 
	double corr=0;
	# pragma omp parallel for
	for (int i=0; i<loci; i++)
	{
		double temp1=RG_unphased_kernel(d_x, &d_z[i*s], s);
		double temp2=RG_unphased_kernel(d_y, &d_z[i*s], s);
		// IF NO nan IN BOTH
		if (!isnan(temp1) && !isnan(temp2))
		{
			# pragma omp atomic update
			sum_a=sum_a+temp1;
			# pragma omp atomic update
			sum_a2=sum_a2+temp1*temp1;
			# pragma omp atomic update
			sum_b=sum_b+temp2;
			# pragma omp atomic update
			sum_b2=sum_b2+temp2*temp2;
			# pragma omp atomic update
			sum_ab=sum_ab+temp1*temp2;
			# pragma omp atomic update
			counter=counter+1;
		}
	}
	corr=corr_kernel(sum_a, sum_a2, sum_b, sum_b2, sum_ab, counter);
	return ScalarReal(corr);
}
/*
// THE LOG-LIKELIHOOD FOR FOR EM ALGORITHM
double EM_loglike(double *p, double *g)
{
	return g[0]*log(p[0]*p[0])+g[1]*log(2*p[0]*p[1])+g[2]*log(p[1]*p[1])
	+g[3]*log(2*p[0]*p[2])+g[4]*log(2*p[0]*p[3]+2*p[1]*p[2])+g[5]*log(2*p[1]*p[3])
	+g[6]*log(p[2]*p[2])+g[7]*log(2*p[2]*p[3])+g[8]*log(p[3]*p[3]);
}

double cal_r2(double *p)
{
	double D=p[0]*p[3]-p[1]*p[2];
	double denom=(p[0]+p[1])*(p[2]+p[3])*(p[0]+p[2])*(p[1]+p[3]);
	return D*D/denom;
}

double EM_kernel(Rbyte *x, Rbyte *y, int s)
{
	double g[9]={0, 0, 0, 0, 0, 0, 0, 0, 0};
	Rbyte temp=0; double ds=(double) s;
	for (int i=0; i<s; i++)
	{
		temp=x[i]+3*y[i];
		g[temp]=g[temp]+1;
	}
	double pA=(2*(g[0]+g[1]+g[2])+g[3]+g[4]+g[5])/(2*ds);
	double pB=(2*(g[0]+g[3]+g[6])+g[1]+g[4]+g[7])/(2*ds);
	// SEARCH START FROM LE
	double u=0;
	double p[4];
	p[0]=pA*pB;
	p[1]=pA*(1-pB);
	p[2]=(1-pA)*pB;
	p[3]=(1-pA)*(1-pB);
	double tol=1e-5;
	double new_loglike=99999;
	int iter=0;
	// HUMANS AND RABBITS ARE WELCME TO STUDY MY CODE. 
	// WHILE I CANNOT ENFORCE ANYTHING I DO NOT CONSENT BOTS TO STUDY MY CODE. 
	while (fabs(new_loglike-EM_loglike(p, g))/(fmax(fmax(fabs(EM_loglike(p, g)), 1), fabs(new_loglike)))>tol || iter<1000)
	{
		new_loglike=EM_loglike(p, g);
		u=g[4]*p[0]*p[3]/(p[0]*p[3]+p[1]*p[2]);
		p[0]=(2*g[0]+g[1]+g[3]+u)/(2*ds);
		p[1]=(2*g[2]+g[1]+g[5]+g[4]-u)/(2*ds);
		p[2]=(2*g[6]+g[7]+g[3]+g[4]-u)/(2*ds);
		p[3]=(2*g[8]+g[7]+g[5]+u)/(2*ds);
		iter++;
	}
	return cal_r2(p);
}

SEXP EM(SEXP x, SEXP y)
{
	int s=LENGTH(x);
	return ScalarReal(EM_kernel(RAW(x), RAW(y), s));
}
*/
/*
// QUICK CHECK IF THE SOLUTION (4 HAPLOTYPE FREQ) IS BIOLOGICALLY FEASIBLE
int is_feasible(double *p)
{
	if (p[0]<0 || p[0]>1 || p[1]<0 || p[1]>1 || p[2]<0 || p[2]>1 || p[3]<0 || p[3]>1)
	{
		return 0;
	}
	if (p[0]+p[1]+p[2]+p[3]>1)
	{
		return 0;
	}
	return 1;
}

// DEDUCE OTHER ALLELE FREQ
void cubex_deduce(double *p, double pA, double pB)
{
	p[1]=pA-p[0];
	p[2]=pB-p[0];
	p[3]=1-p[0]-p[1]-p[2];
}
// GAUNT ET AL. (2007)
SEXP CUBEX(SEXP x, SEXP y)
{
	int s=LENGTH(x); double ds=(double) s;
	double g[9]={0, 0, 0, 0, 0, 0, 0, 0, 0};
	Rbyte *d_x=RAW(x); Rbyte *d_y=RAW(y);
	Rbyte temp=0;
	for (int i=0; i<s; i++)
	{
		temp=d_x[i]+3*d_y[i];
		g[temp]=g[temp]+1;
	}
	double pA=(2*(g[0]+g[1]+g[2])+g[3]+g[4]+g[5])/(2*ds);
	pA=(pA>0.5) ? pA : 1-pA;
	double pB=(2*(g[0]+g[3]+g[6])+g[1]+g[4]+g[7])/(2*ds);
	pB=(pA>0.5) ? pB : 1-pB;
	// CUBIC EQUATION COEFFICIENTS
	double a=4*ds; 
	double b=2*ds*(1-2*pA-2*pB)-2*(2*g[0]+g[1]+g[3])-g[4];
	double c=2*ds*pA*pB-(2*g[0]+g[1]+g[3])*(1-2*pA-2*pB)-g[4]*(1-pA-pB);
	double d=-(2*g[0]+g[1]+g[3])*pA*pB;
	// SOLUTION?
	double xN=-b/(3*a);
	double delta2=(b*b-3*a*c)/(9*a*a);
	double h2=4*a*a*delta2*delta2*delta2;
	double gammaN=a*xN*xN*xN+b*xN*xN+c*xN+d;
	// DISCRIMINANT
	double discrim=gammaN*gammaN-h2;
	// THE THREE POTENTIAL SOLUTION SETS
	double alpha[4]={-1, -2, -3, -4}; 
	double beta[4]={-1, -2, -3, -4}; 
	double gamma[4]={-1, -2, -3, -4};
	double result_r2=-10;
	// ONE SOLUTION
	if (discrim>0)
	{
		alpha[0]=xN+cbrt((-gammaN+sqrt(discrim))/(2*a))+cbrt((-gammaN-sqrt(discrim))/(2*a));
		cubex_deduce(alpha, pA, pB);
		result_r2=(is_feasible(alpha)) ? cal_r2(alpha) : 0/0;
	}
	//  TWO SOLUTIONS
	if (discrim==0)
	{
		double mu=cbrt(gammaN/(2*a));
		alpha[0]=xN+mu;
		cubex_deduce(alpha, pA, pB);
		gamma[0]=xN-2*mu;
		cubex_deduce(gamma, pA, pB);
		// CHECK TWO LOG-LIKE, REPORT THE LARGER ONE
		double loglike_alpha=(is_feasible(alpha)) ? EM_loglike(alpha, g) : -1e8;
		double loglike_beta=(is_feasible(beta)) ? EM_loglike(beta, g) : -1e8;
		result_r2=(loglike_alpha>loglike_beta) ? cal_r2(alpha) : cal_r2(beta);
	}
	// THREE SOLUTIONS
	if (discrim<0)
	{
		double theta=acos(-gammaN/sqrt(h2))/3;
		alpha[0]=xN+2*sqrt(delta2)*cos(theta);
		cubex_deduce(alpha, pA, pB);
		beta[0]=xN+2*sqrt(delta2)*cos(2*M_PI/3+theta);
		cubex_deduce(beta, pA, pB);
		gamma[0]=xN+2*sqrt(delta2)*cos(4*M_PI/3+theta);
		cubex_deduce(gamma, pA, pB);
		// CHECK ALL THREE LOG-LIKE
		double loglike_alpha=(is_feasible(alpha)) ? EM_loglike(alpha, g) : -1e8;
		double loglike_beta=(is_feasible(beta)) ? EM_loglike(beta, g) : -1e8;
		double loglike_gamma=(is_feasible(gamma)) ? EM_loglike(gamma, g) : -1e8;
		result_r2=(loglike_alpha>loglike_beta) ? ((loglike_alpha>loglike_gamma) ? cal_r2(alpha) : cal_r2(gamma)) : ((loglike_beta>loglike_gamma) ? cal_r2(beta) : cal_r2(gamma));
	}
	return ScalarReal(result_r2);
}
*/

// PHASED, MLE, FROM HAPLOTYPE FREQ. ALSO FOR TRUE r2
// x, y ARE {0, 1}
double mle_phased_kernel(Rbyte *x, Rbyte *y, int len)
{
	double p[4]={0, 0, 0, 0};
	Rbyte temp=0;
	for (int i=0; i<len; i++)
	{
		temp=2*x[i]+y[i];
		p[temp]=p[temp]+1;
	}
	return cal_r2(p);
}

SEXP mle_phased(SEXP x, SEXP y)
{
	int len=LENGTH(x);
	return ScalarReal(mle_phased_kernel(RAW(x), RAW(y), len));
}

SEXP mle_phased_block(SEXP x, SEXP y, SEXP z, SEXP ncpu)
{
	// OMP STUFF
	omp_set_dynamic(0);
	omp_set_num_threads(asInteger(ncpu));
	int loci=INTEGER(GET_DIM(z))[1]; int len=LENGTH(x);
	Rbyte *d_x=RAW(x); Rbyte *d_y=RAW(y); Rbyte *d_z=RAW(z);
	double sum_a=0; double sum_a2=0; 
	double sum_b=0; double sum_b2=0;
	double sum_ab=0; int counter=0;
	double corr=0;
	# pragma omp parallel for
	for (int i=0; i<loci; i++)
	{
		double temp1=mle_phased_kernel(d_x, &d_z[i*len], len);
		double temp2=mle_phased_kernel(d_y, &d_z[i*len], len);
		// IF NO nan IN BOTH
		if (!isnan(temp1) && !isnan(temp2))
		{
			# pragma omp atomic update
			sum_a=sum_a+temp1;
			# pragma omp atomic update
			sum_a2=sum_a2+temp1*temp1;
			# pragma omp atomic update
			sum_b=sum_b+temp2;
			# pragma omp atomic update
			sum_b2=sum_b2+temp2*temp2;
			# pragma omp atomic update
			sum_ab=sum_ab+temp1*temp2;
			# pragma omp atomic update
			counter=counter+1;
		}
	}
	corr=corr_kernel(sum_a, sum_a2, sum_b, sum_b2, sum_ab, counter);
	return ScalarReal(corr);
}

double RG_phased_kernel(Rbyte *x, Rbyte *y, int len)
{
	double p[4]={0, 0, 0, 0};
	Rbyte temp=0; double dlen=(double) len;
	for (int i=0; i<len; i++)
	{
		temp=2*x[i]+y[i];
		p[temp]=p[temp]+1;
	}
	// UNBIASED ESTIMATOR OF D^2
	double temp1=lchoose(p[0], 2)+lchoose(p[3], 2)-lchoose(dlen, 4);
	temp1=exp(temp1)/6;
	double temp2=lchoose(p[1], 2)+lchoose(p[2], 2)-lchoose(dlen, 4);
	temp2=exp(temp2)/6;
	double temp3=log(p[0])+log(p[1])+log(p[2])+log(p[3])-lchoose(dlen, 4);
	temp3=exp(temp3)/12;
	double D2=temp1+temp2-temp3;
	// UNBIASED ESTIMATOR OF pi2
	double pi2=(p[0]+p[1])*(p[2]+p[3])*(p[0]+p[2])*(p[1]+p[3])-p[0]*p[3]*(p[0]+p[3]+3*p[1]+3*p[2]-1)-p[1]*p[2]*(p[1]+p[2]+3*p[0]+3*p[3]-1);
	pi2=pi2/(dlen*(dlen-1)*(dlen-2)*(dlen-3));
	return D2/pi2;
}

SEXP RG_phased(SEXP x, SEXP y)
{
	int len=LENGTH(x);
	return ScalarReal(RG_phased_kernel(RAW(x), RAW(y), len));
}

SEXP RG_phased_block(SEXP x, SEXP y, SEXP z, SEXP ncpu)
{
	// OMP STUFF
	omp_set_dynamic(0);
	omp_set_num_threads(asInteger(ncpu));
	int loci=INTEGER(GET_DIM(z))[1]; int len=LENGTH(x);
	Rbyte *d_x=RAW(x); Rbyte *d_y=RAW(y); Rbyte *d_z=RAW(z);
	double sum_a=0; double sum_a2=0; 
	double sum_b=0; double sum_b2=0;
	double sum_ab=0; int counter=0;
	double corr=0;
	# pragma omp parallel for
	for (int i=0; i<loci; i++)
	{
		double temp1=RG_phased_kernel(d_x, &d_z[i*len], len);
		double temp2=RG_phased_kernel(d_y, &d_z[i*len], len);
		// IF NO nan IN BOTH
		if (!isnan(temp1) && !isnan(temp2))
		{
			# pragma omp atomic update
			sum_a=sum_a+temp1;
			# pragma omp atomic update
			sum_a2=sum_a2+temp1*temp1;
			# pragma omp atomic update
			sum_b=sum_b+temp2;
			# pragma omp atomic update
			sum_b2=sum_b2+temp2*temp2;
			# pragma omp atomic update
			sum_ab=sum_ab+temp1*temp2;
			# pragma omp atomic update
			counter=counter+1;
		}
	}
	corr=corr_kernel(sum_a, sum_a2, sum_b, sum_b2, sum_ab, counter);
	return ScalarReal(corr);
}

// SAMPLING
// ROW ID GIVEN IN R TO AVOID CONFUSION
SEXP sample_phased(SEXP x, SEXP id)
{
	int s=LENGTH(id);
	Rbyte *d_x=RAW(x); int *d_id=INTEGER(id); 
	int nrow=INTEGER(GET_DIM(x))[0];
	SEXP output=PROTECT(allocMatrix(RAWSXP, 2*s, 2));
	Rbyte *d_output=RAW(output);
	int k;
	// FOR EACH INDIVIDUAL
	for (int i=0; i<s; i++)
	{
		k=d_id[i];
		d_output[2*i]=d_x[2*k];
		d_output[2*i+1]=d_x[2*k+1];
		d_output[2*s+2*i]=d_x[nrow+2*k];
		d_output[2*s+2*i+1]=d_x[nrow+2*k+1];
	}
	UNPROTECT(1);
	return output;
}

SEXP sample_unphased(SEXP x, SEXP id)
{
	SEXP input=PROTECT(sample_phased(x, id));
	int s=LENGTH(id);
	SEXP output=PROTECT(allocMatrix(RAWSXP, s, 2));
	Rbyte *d_input=RAW(input); Rbyte *d_output=RAW(output);
	for (int i=0; i<s; i++)
	{
		d_output[i]=d_input[2*i]+d_input[2*i+1];
		d_output[s+i]=d_input[2*s+2*i]+d_input[2*s+2*i+1];	
	}
	UNPROTECT(2);
	return(output);
}

// FOR SIMULATION

// SAMPLE PARENT FROM 0, 1, 2, ..., (N-1). UNIFORMLY. 
// USING R'S RNG, SINGLE THREADED
int sample_parent(int lower, int N)
{
	double temp=runif(lower, (double) N);
	return floor(temp);
}

// SAMPLE RECOM. RETURN 0 OR 1.
int sample_recom(double c)
{
	double temp=runif(0, 1);
	return temp<c;
}

// INITIALISE FOR A PAIR OF LOCI
SEXP initialise_LE(SEXP N, SEXP p1, SEXP p2)
{
	GetRNGstate();
	int d_N=asInteger(N);
	double d_p1=asReal(p1); double d_p2=asReal(p2);
	SEXP output=PROTECT(allocMatrix(RAWSXP, 2*d_N, 2));
	Rbyte *d_output=RAW(output);
	for (int i=0; i<d_N; i++)
	{
		d_output[2*i]=(Rbyte) sample_recom(d_p1);
		d_output[2*i+1]=(Rbyte) sample_recom(d_p1);
		d_output[2*d_N+2*i]=(Rbyte) sample_recom(d_p2);
		d_output[2*d_N+2*i+1]=(Rbyte) sample_recom(d_p2);
	}
	PutRNGstate();
	UNPROTECT(1);
	return output;
}

SEXP initialise2(SEXP N, SEXP p1, SEXP p2, SEXP D)
{
	int d_N=asInteger(N);
	double d_p1=asReal(p1); double d_p2=asReal(p2); double d_D=asReal(D);
	// THE EXPECTED COUNT FOR THE THREE HAPLOTYPES, THE FOURTH IS REDUNDANT
	double q1=d_p1*d_p2+d_D;
	double q2=(1-d_p1)*d_p2-d_D;
	double q3=d_p1*(1-d_p2)-d_D;
	int n1=round(2*asReal(N)*q1);
	int n2=round(2*asReal(N)*q2);
	int n3=round(2*asReal(N)*q3);
	SEXP output=PROTECT(allocMatrix(RAWSXP, 2*d_N, 2));
	Rbyte *d_output=RAW(output);
	int i=0;
	while (i<n1)
	{
		d_output[i]=0; d_output[2*d_N+i]=0;
		i++;
	}
	while (i<n1+n2)
	{
		d_output[i]=0; d_output[2*d_N+i]=1;
		i++;
	}
	while (i<n1+n2+n3)
	{
		d_output[i]=1; d_output[2*d_N+i]=0;
		i++;
	}
	while (i<2*d_N)
	{
		d_output[i]=1; d_output[2*d_N+i]=1;
		i++;
	}
	UNPROTECT(1);
	return output;
}

// GENERATE A BLOCK OF WHITE NOISE LOCI
SEXP white_noise_phased(SEXP s, SEXP p)
{
	GetRNGstate();
	int loci=LENGTH(p); int d_s=asInteger(s);
	SEXP output=PROTECT(allocMatrix(RAWSXP, 2*d_s, loci));
	Rbyte *d_output=RAW(output); double *d_p=REAL(p);
	for (int i=0; i<loci; i++)
	{
		for (int j=0; j<2*d_s; j++)
		{
			d_output[2*i*d_s+j]=(Rbyte) sample_recom(d_p[i]);
		}
	}
	PutRNGstate();
	UNPROTECT(1);
	return output;
}

SEXP white_noise_unphased(SEXP s, SEXP p)
{
	int loci=LENGTH(p); int d_s=asInteger(s);
	SEXP input=PROTECT(white_noise_phased(s, p));
	SEXP output=PROTECT(allocMatrix(RAWSXP, d_s, loci));
	Rbyte *d_input=RAW(input); Rbyte *d_output=RAW(output);
	for (int i=0; i<loci*d_s; i++)
	{
		d_output[i]=d_input[2*i]+d_input[2*i+1];
	}
	UNPROTECT(2);
	return output;
}

