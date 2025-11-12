import React, { useRef } from 'react';
import { motion, useInView } from 'framer-motion';
import { 
  SiPython, SiJavascript, SiReact, SiNodedotjs, SiTailwindcss, 
  SiDocker, SiMongodb, SiPostgresql, SiFastapi, SiGit 
} from 'react-icons/si';
import { FiDatabase, FiCpu } from 'react-icons/fi';

const Skills = () => {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-100px" });

  const skillCategories = [
    {
      title: 'Lenguajes de Programación',
      skills: [
        { name: 'Python', level: 95, icon: <SiPython />, color: '#3776AB' },
        { name: 'JavaScript', level: 90, icon: <SiJavascript />, color: '#F7DF1E' },
        { name: 'SQL', level: 85, icon: <FiDatabase />, color: '#4479A1' },
      ],
    },
    {
      title: 'Frontend',
      skills: [
        { name: 'React', level: 90, icon: <SiReact />, color: '#61DAFB' },
        { name: 'TailwindCSS', level: 88, icon: <SiTailwindcss />, color: '#06B6D4' },
        { name: 'HTML/CSS', level: 92, icon: null, color: '#E34F26' },
      ],
    },
    {
      title: 'Backend & Bases de Datos',
      skills: [
        { name: 'Node.js', level: 85, icon: <SiNodedotjs />, color: '#339933' },
        { name: 'FastAPI', level: 88, icon: <SiFastapi />, color: '#009688' },
        { name: 'MongoDB', level: 82, icon: <SiMongodb />, color: '#47A248' },
        { name: 'PostgreSQL', level: 80, icon: <SiPostgresql />, color: '#4169E1' },
      ],
    },
    {
      title: 'Herramientas & Tecnologías',
      skills: [
        { name: 'Docker', level: 78, icon: <SiDocker />, color: '#2496ED' },
        { name: 'Git', level: 90, icon: <SiGit />, color: '#F05032' },
        { name: 'IA/ML', level: 85, icon: <FiCpu />, color: '#FF6F00' },
      ],
    },
  ];

  const containerVariants = {
    hidden: { opacity: 0 },
    visible: {
      opacity: 1,
      transition: {
        staggerChildren: 0.1,
      },
    },
  };

  const itemVariants = {
    hidden: { y: 50, opacity: 0 },
    visible: {
      y: 0,
      opacity: 1,
      transition: { duration: 0.5 },
    },
  };

  return (
    <section
      id="skills"
      ref={ref}
      className="py-20 bg-white dark:bg-gray-900"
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
            Habilidades <span className="gradient-text">Técnicas</span>
          </h2>
          <div className="w-24 h-1 bg-gradient-to-r from-blue-500 to-purple-600 mx-auto rounded-full"></div>
          <p className="mt-6 text-lg text-gray-600 dark:text-gray-400 max-w-2xl mx-auto">
            Tecnologías y herramientas con las que trabajo para crear soluciones innovadoras
          </p>
        </motion.div>

        {/* Skills Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-12">
          {skillCategories.map((category, categoryIndex) => (
            <motion.div
              key={categoryIndex}
              variants={itemVariants}
              className="space-y-6"
            >
              <h3 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
                {category.title}
              </h3>
              
              {category.skills.map((skill, skillIndex) => (
                <div key={skillIndex} className="space-y-2">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center space-x-3">
                      <span 
                        className="text-2xl"
                        style={{ color: skill.color }}
                      >
                        {skill.icon}
                      </span>
                      <span className="text-lg font-semibold text-gray-800 dark:text-gray-200">
                        {skill.name}
                      </span>
                    </div>
                    <span className="text-sm font-mono text-gray-600 dark:text-gray-400">
                      {skill.level}%
                    </span>
                  </div>
                  
                  {/* Progress Bar */}
                  <div className="h-3 bg-gray-200 dark:bg-gray-700 rounded-full overflow-hidden">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={isInView ? { width: `${skill.level}%` } : { width: 0 }}
                      transition={{ duration: 1, delay: categoryIndex * 0.2 + skillIndex * 0.1 }}
                      className="h-full rounded-full relative"
                      style={{
                        background: `linear-gradient(90deg, ${skill.color}, ${skill.color}dd)`,
                      }}
                    >
                      <div className="absolute inset-0 bg-white/20 animate-pulse"></div>
                    </motion.div>
                  </div>
                </div>
              ))}
            </motion.div>
          ))}
        </div>

        {/* Additional Skills Tags */}
        <motion.div
          variants={itemVariants}
          className="mt-16 text-center"
        >
          <h4 className="text-xl font-semibold text-gray-900 dark:text-white mb-6">
            Otras Competencias
          </h4>
          <div className="flex flex-wrap justify-center gap-3">
            {[
              'Metodologías Ágiles',
              'Scrum',
              'REST APIs',
              'GraphQL',
              'CI/CD',
              'Testing',
              'Microservicios',
              'Cloud Computing',
              'Data Analysis',
              'Machine Learning',
              'NLP',
              'Web Scraping',
            ].map((tag, index) => (
              <motion.span
                key={index}
                whileHover={{ scale: 1.1, y: -5 }}
                className="px-4 py-2 bg-gradient-to-r from-blue-500/10 to-purple-600/10 border border-blue-500/30 dark:border-purple-600/30 rounded-full text-sm font-medium text-gray-700 dark:text-gray-300 hover:from-blue-500/20 hover:to-purple-600/20 transition-all duration-300 cursor-default"
              >
                {tag}
              </motion.span>
            ))}
          </div>
        </motion.div>
      </motion.div>
    </section>
  );
};

export default Skills;
