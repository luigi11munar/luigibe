import React from 'react';
import { motion } from 'framer-motion';
import { useInView } from 'framer-motion';
import { useRef } from 'react';
import { FiCode, FiDatabase, FiCpu } from 'react-icons/fi';

const About = () => {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-100px" });

  const containerVariants = {
    hidden: { opacity: 0 },
    visible: {
      opacity: 1,
      transition: {
        staggerChildren: 0.2,
      },
    },
  };

  const itemVariants = {
    hidden: { y: 50, opacity: 0 },
    visible: {
      y: 0,
      opacity: 1,
      transition: { duration: 0.6 },
    },
  };

  const highlights = [
    {
      icon: <FiCode size={32} />,
      title: 'Desarrollo Full Stack',
      description: 'Experiencia en React, Node.js, Python y tecnologías modernas para crear aplicaciones web robustas y escalables.',
    },
    {
      icon: <FiDatabase size={32} />,
      title: 'Análisis de Datos',
      description: 'Transformación de datos en insights accionables utilizando Python, pandas y herramientas de visualización.',
    },
    {
      icon: <FiCpu size={32} />,
      title: 'Inteligencia Artificial',
      description: 'Implementación de soluciones con IA, machine learning y procesamiento de lenguaje natural para resolver problemas complejos.',
    },
  ];

  return (
    <section
      id="about"
      ref={ref}
      className="py-20 bg-gradient-to-br from-gray-50 to-gray-100 dark:from-gray-900 dark:to-gray-800"
    >
      <motion.div
        variants={containerVariants}
        initial="hidden"
        animate={isInView ? "visible" : "hidden"}
        className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8"
      >
        {/* Section Title */}
        <motion.div variants={itemVariants} className="text-center mb-16">
          <h2 className="text-4xl sm:text-5xl font-bold text-gray-900 dark:text-white mb-4">
            Sobre <span className="gradient-text">Mí</span>
          </h2>
          <div className="w-24 h-1 bg-gradient-to-r from-blue-500 to-purple-600 mx-auto rounded-full"></div>
        </motion.div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-center">
          {/* Image Section */}
          <motion.div variants={itemVariants} className="relative">
            <div className="relative rounded-2xl overflow-hidden shadow-2xl">
              <img
                src="https://images.unsplash.com/photo-1519389950473-47ba0277781c?w=800&h=600&fit=crop"
                alt="Desarrollador trabajando"
                className="w-full h-auto object-cover"
              />
              <div className="absolute inset-0 bg-gradient-to-tr from-blue-500/20 to-purple-600/20"></div>
            </div>
            {/* Floating decoration */}
            <div className="absolute -top-6 -right-6 w-32 h-32 bg-blue-500/20 rounded-full blur-2xl animate-float"></div>
            <div className="absolute -bottom-6 -left-6 w-32 h-32 bg-purple-500/20 rounded-full blur-2xl animate-float animation-delay-2000"></div>
          </motion.div>

          {/* Content Section */}
          <motion.div variants={itemVariants} className="space-y-6">
            <h3 className="text-3xl font-bold text-gray-900 dark:text-white">
              Ingeniero de Sistemas Colombiano
            </h3>
            <p className="text-lg text-gray-700 dark:text-gray-300 leading-relaxed">
              Soy un profesional apasionado por la tecnología y la innovación, con experiencia en el desarrollo de soluciones integrales que combinan ingeniería de software, análisis de datos e inteligencia artificial.
            </p>
            <p className="text-lg text-gray-700 dark:text-gray-300 leading-relaxed">
              Mi enfoque se centra en crear sistemas inteligentes que no solo resuelvan problemas técnicos, sino que también generen valor real para los usuarios y las organizaciones. Me especializo en transformar ideas complejas en aplicaciones funcionales, escalables y elegantes.
            </p>
            <p className="text-lg text-gray-700 dark:text-gray-300 leading-relaxed">
              Con experiencia en metodologías ágiles y trabajo colaborativo, busco constantemente aprender nuevas tecnologías y aplicar las mejores prácticas en cada proyecto que emprendo.
            </p>

            {/* Stats */}
            <div className="grid grid-cols-3 gap-4 pt-6">
              <div className="text-center p-4 bg-white dark:bg-gray-800 rounded-lg shadow-md">
                <div className="text-3xl font-bold text-primary">5+</div>
                <div className="text-sm text-gray-600 dark:text-gray-400">Años Experiencia</div>
              </div>
              <div className="text-center p-4 bg-white dark:bg-gray-800 rounded-lg shadow-md">
                <div className="text-3xl font-bold text-secondary">20+</div>
                <div className="text-sm text-gray-600 dark:text-gray-400">Proyectos</div>
              </div>
              <div className="text-center p-4 bg-white dark:bg-gray-800 rounded-lg shadow-md">
                <div className="text-3xl font-bold text-accent">10+</div>
                <div className="text-sm text-gray-600 dark:text-gray-400">Tecnologías</div>
              </div>
            </div>
          </motion.div>
        </div>

        {/* Highlights */}
        <motion.div
          variants={containerVariants}
          className="grid grid-cols-1 md:grid-cols-3 gap-8 mt-20"
        >
          {highlights.map((item, index) => (
            <motion.div
              key={index}
              variants={itemVariants}
              whileHover={{ y: -10, scale: 1.02 }}
              className="p-8 bg-white dark:bg-gray-800 rounded-2xl shadow-lg hover:shadow-2xl transition-all duration-300 border border-gray-200 dark:border-gray-700"
            >
              <div className="text-primary mb-4">{item.icon}</div>
              <h4 className="text-xl font-bold text-gray-900 dark:text-white mb-3">
                {item.title}
              </h4>
              <p className="text-gray-600 dark:text-gray-400 leading-relaxed">
                {item.description}
              </p>
            </motion.div>
          ))}
        </motion.div>
      </motion.div>
    </section>
  );
};

export default About;
